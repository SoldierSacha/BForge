"""Printed fit of Gade (2019) at the operating point of Tables 3.3 and 6.1, for ``rebco_gade.md``.

The sheet is ``validation/audits/rebco_gade.md`` (section "Checked against the source
itself": "Table 3.3 against the fit", the p. 85 statement and the swap of alpha and beta).
Eq. (5.18) is evaluated with the constants of Table 5.2 and with T_c0 = 90 K, as printed,
and 92 K. It reads no file and takes nothing from ``bforge``. Run it from the repository
root::

    uv run python validation/audits/rebco_gade_checks/operating_point.py

It prints T_c at 13.5 T, for the p. 85 statement "Tc which is 70 K even at 13.5 T", and
T_c at 13.27 T. Then, at 13.27 T, 4.5 K and 50 kA, for the REBCO areas 1.46 mm^2 (Table
3.2), 1.826 mm^2 (Tables 5.3 and 6.1) and 1.900 mm^2 (implied by Fig. 3.8 against Fig. 5.9),
it prints J_c, I_op/I_c, the current sharing temperature solved exactly from
J_c(B, T_cs) = I_op / area by bisection, the linear estimate of Eq. (5.12) and their
margins. Last, it prints the fit with alpha and beta as printed and swapped at three points
of the 4.2 and 14 K lines of Fig. 5.9.
"""

import sys

from gade_figures import A_FIT, ALPHA, B_IRR0, BETA, P_EXP, Q_EXP

OPERATING_FIELD = 13.27  # T
OPERATING_TEMPERATURE = 4.5  # K
OPERATING_CURRENT = 50e3  # A
# REBCO areas of Table 3.2, of Tables 5.3 and 6.1, and implied by Fig. 3.8, in m^2.
REBCO_AREAS = (1.46e-6, 1.826e-6, 1.90e-6)
BISECTION_STEPS = 200
# Field in T, temperature in K and J_c in A/m^2 at three points of the 4.2 and 14 K lines
# of Fig. 5.9.
FIG_5_9_LINE_POINTS = [(10.24, 4.2, 4.625e10), (19.75, 4.2, 3.043e10), (5.17, 14.0, 5.061e10)]


def critical_current_density(
    peak_coil_field: float,
    conductor_temperature: float,
    zero_field_critical_temperature: float,
    alpha: float = ALPHA,
    beta: float = BETA,
) -> float:
    """Return J_c(B, T) of Eq. (5.18), and 0 where B is not between 0 and B_irr(T).

    Parameters
    ----------
    peak_coil_field : float
        Field B, in T.
    conductor_temperature : float
        Temperature T, in K.
    zero_field_critical_temperature : float
        T_c0, in K.
    alpha : float
        Exponent alpha of B_irr(T), without unit.
    beta : float
        Exponent beta of B_irr, without unit.

    Returns
    -------
    float
        J_c, in A/m^2.
    """
    irreversibility_field = (
        B_IRR0 * (1 - conductor_temperature / zero_field_critical_temperature) ** alpha
    )
    reduced_field = peak_coil_field / irreversibility_field
    if not 0 < reduced_field < 1:
        return 0.0
    return (
        A_FIT
        / peak_coil_field
        * irreversibility_field**beta
        * reduced_field**P_EXP
        * (1 - reduced_field) ** Q_EXP
    )


def critical_temperature(peak_coil_field: float, zero_field_critical_temperature: float) -> float:
    """Return T_c(B), the temperature at which B_irr(T) = B, in K.

    Parameters
    ----------
    peak_coil_field : float
        Field B, in T.
    zero_field_critical_temperature : float
        T_c0, in K.

    Returns
    -------
    float
        T_c, in K.
    """
    return zero_field_critical_temperature * (1 - (peak_coil_field / B_IRR0) ** (1 / ALPHA))


def current_sharing_temperature(
    superconductor_current_density: float, zero_field_critical_temperature: float
) -> float:
    """Return the T_cs at which J_c(13.27 T, T_cs) = J, by bisection between 4.5 K and T_c.

    Parameters
    ----------
    superconductor_current_density : float
        Current density J, in A/m^2.
    zero_field_critical_temperature : float
        T_c0, in K.

    Returns
    -------
    float
        Lower end of the bracket after the last step, in K.
    """
    lower = OPERATING_TEMPERATURE
    upper = critical_temperature(OPERATING_FIELD, zero_field_critical_temperature)
    for _ in range(BISECTION_STEPS):
        middle = 0.5 * (lower + upper)
        density = critical_current_density(OPERATING_FIELD, middle, zero_field_critical_temperature)
        if density > superconductor_current_density:
            lower = middle
        else:
            upper = middle
    return lower


def print_operating_point(rebco_area: float, zero_field_critical_temperature: float) -> None:
    """Print I_op/I_c and the current sharing temperature at the operating point.

    Parameters
    ----------
    rebco_area : float
        Area of REBCO, in m^2.
    zero_field_critical_temperature : float
        T_c0, in K.
    """
    superconductor_current_density = OPERATING_CURRENT / rebco_area
    density = critical_current_density(
        OPERATING_FIELD, OPERATING_TEMPERATURE, zero_field_critical_temperature
    )
    critical_current = density * rebco_area
    tc = critical_temperature(OPERATING_FIELD, zero_field_critical_temperature)
    linear_tcs = tc - OPERATING_CURRENT / critical_current * (tc - OPERATING_TEMPERATURE)
    exact_tcs = current_sharing_temperature(
        superconductor_current_density, zero_field_critical_temperature
    )
    sys.stdout.write(
        f"   area {rebco_area * 1e6:.3f} mm2: Jc(13.27 T, 4.5 K) {density:.4e} A/m2, "
        f"Iop/Ic {OPERATING_CURRENT / critical_current:.3f}; "
        f"exact Tcs {exact_tcs:.2f} K (margin {exact_tcs - OPERATING_TEMPERATURE:.2f}); "
        f"Eq.(5.12) Tcs {linear_tcs:.2f} K (margin {linear_tcs - OPERATING_TEMPERATURE:.2f})\n"
    )


def main() -> None:
    """Print the fit at the operating point with T_c0 = 90 and 92 K, then the swap check."""
    for zero_field_critical_temperature in (90.0, 92.0):
        sys.stdout.write(
            f"Tc0={zero_field_critical_temperature}: "
            f"Tc(13.5 T) = {critical_temperature(13.5, zero_field_critical_temperature):.2f} K; "
            f"Tc(13.27 T) = {critical_temperature(13.27, zero_field_critical_temperature):.2f} K\n"
        )
        for rebco_area in REBCO_AREAS:
            print_operating_point(rebco_area, zero_field_critical_temperature)
    sys.stdout.write("alpha/beta swap against the Fig. 5.9 4.2 K and 14 K lines:\n")
    for peak_coil_field, conductor_temperature, line_density in FIG_5_9_LINE_POINTS:
        printed = critical_current_density(peak_coil_field, conductor_temperature, 90)
        swapped = critical_current_density(peak_coil_field, conductor_temperature, 90, BETA, ALPHA)
        sys.stdout.write(
            f"   B={peak_coil_field} T, T={conductor_temperature} K: line {line_density:.3e}; "
            f"printed {printed:.3e}; swapped {swapped:.3e}\n"
        )


if __name__ == "__main__":
    main()
