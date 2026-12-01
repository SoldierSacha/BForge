"""Resistivity and specific heat of copper at the temperatures of the sheet's table.

The sheet is ``validation/audits/nist_monograph_177.md``. Run it from the repository root
with the system Python::

    python3 -I validation/audits/nist_monograph_177_checks/reference_rows.py

Every number it prints is computed here from the equations in ``equations.py``; none is
printed in NIST Monograph 177, which has no table of the resistivity. For RRR = 100 it
prints, at each temperature:

- rho of Eq. (8-1) at zero field, in Ohm m, with the exponent ``P2 - P4`` that the figures
  were drawn with and rho_o = 15.53e-9 / RRR, then with the printed exponent ``P2 + P4``, and
  with rho_o = 15.4e-9 / (RRR - 1) of NBSIR 84-3007;
- the product B S(T) at 12 T with S(T) = 15.53e-9 / rho(T), d rho / rho of Eq. (8-7) and
  rho (1 + d rho / rho), then the same with S(T) = rho(273 K) / rho(T) of Eq. (8-1) itself;
- Cp of Eq. (7-1) with the printed coefficients, in J/(kg K), and its product with the
  density at 293 K of Table 1.1, in J/(m^3 K).

It then prints the ratio rho(273 K) / rho(4 K) and rho(293 K) / rho(4.2 K) that Eq. (8-1)
gives for a nominal RRR. It takes nothing from ``bforge``.
"""

import importlib.util
import sys
from pathlib import Path
from types import ModuleType

TEMPERATURES = (4.2, 10.0, 20.0, 30.0, 50.0, 77.0, 100.0, 150.0, 200.0, 250.0, 300.0)
RRR = 100.0
FIELD = 12.0  # T


def load_equations() -> ModuleType:
    """Return the module ``equations.py`` of this folder."""
    spec = importlib.util.spec_from_file_location(
        "equations", Path(__file__).with_name("equations.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def print_zero_field(equations: ModuleType) -> None:
    """Print Eq. (8-1) at zero field for the two exponents and the two rho_o."""
    monograph = equations.residual_resistivity_monograph(RRR)
    nbsir = equations.residual_resistivity_nbsir(RRR)
    sys.stdout.write(f"rho_o = {monograph:.5e} (monograph), {nbsir:.5e} (NBSIR) Ohm m\n")
    sys.stdout.write("T [K]  rho, P2 - P4  rho, P2 + P4 (printed)  rho, P2 - P4, NBSIR rho_o\n")
    for temperature in TEMPERATURES:
        figures = equations.resistivity(temperature, monograph, equations.EXPONENT_OF_THE_FIGURES)
        printed = equations.resistivity(temperature, monograph, equations.EXPONENT_AS_PRINTED)
        other = equations.resistivity(temperature, nbsir, equations.EXPONENT_OF_THE_FIGURES)
        sys.stdout.write(f"{temperature:5.1f}  {figures:.5e}  {printed:.5e}  {other:.5e}\n")


def print_in_field(equations: ModuleType) -> None:
    """Print Eq. (8-7) at 12 T on the resistivity of Eq. (8-1)."""
    rho_o = equations.residual_resistivity_monograph(RRR)
    exponent = equations.EXPONENT_OF_THE_FIGURES
    ice_point = equations.resistivity(273.0, rho_o, exponent)
    sys.stdout.write(f"rho(273 K) of Eq. (8-1) = {ice_point:.5e} Ohm m\n")
    sys.stdout.write(
        "T [K]  B S [T]  d rho / rho  rho(12 T) [Ohm m]  with S from Eq. (8-1): B S, rho(12 T)\n"
    )
    for temperature in TEMPERATURES:
        zero_field = equations.resistivity(temperature, rho_o, exponent)
        product = FIELD * equations.RESISTIVITY_273_K / zero_field
        ratio = equations.magnetoresistance_ratio(product)
        own_product = FIELD * ice_point / zero_field
        own_ratio = equations.magnetoresistance_ratio(own_product)
        sys.stdout.write(
            f"{temperature:5.1f}  {product:8.2f}  {ratio:.5f}  {zero_field * (1.0 + ratio):.5e}  "
            f"{own_product:8.2f}  {zero_field * (1.0 + own_ratio):.5e}\n"
        )


def print_specific_heat(equations: ModuleType) -> None:
    """Print Eq. (7-1) with the printed coefficients and the heat capacity per volume."""
    sys.stdout.write("T [K]  Cp, Eq. (7-1) as printed [J/(kg K)]  density(293 K) Cp [J/(m^3 K)]\n")
    for temperature in TEMPERATURES:
        heat = equations.specific_heat(temperature, equations.SPECIFIC_HEAT_COEFFICIENTS)
        sys.stdout.write(f"{temperature:5.1f}  {heat:.5g}  {equations.DENSITY_293_K * heat:.5e}\n")


def print_ratios(equations: ModuleType) -> None:
    """Print the resistivity ratios that Eq. (8-1) gives for a nominal RRR."""
    exponent = equations.EXPONENT_OF_THE_FIGURES
    sys.stdout.write(
        "nominal RRR  rho(273 K)/rho(4 K)  rho(293 K)/rho(4.2 K)  rho(273 K) [Ohm m]\n"
    )
    for rrr in (30.0, 50.0, 100.0, 300.0, 1000.0, 3000.0):
        rho_o = equations.residual_resistivity_monograph(rrr)
        ice_point = equations.resistivity(273.0, rho_o, exponent)
        room = equations.resistivity(293.0, rho_o, exponent)
        sys.stdout.write(
            f"{rrr:6.0f}  {ice_point / equations.resistivity(4.0, rho_o, exponent):9.2f}  "
            f"{room / equations.resistivity(4.2, rho_o, exponent):9.2f}  {ice_point:.5e}\n"
        )
    intrinsic = equations.intrinsic_resistivity(273.0, exponent)
    sys.stdout.write(f"rho_i(273 K) = {intrinsic:.5e} Ohm m\n")


def main() -> None:
    """Print the rows of the sheet's table."""
    equations = load_equations()
    print_zero_field(equations)
    print_in_field(equations)
    print_specific_heat(equations)
    print_ratios(equations)


if __name__ == "__main__":
    main()
