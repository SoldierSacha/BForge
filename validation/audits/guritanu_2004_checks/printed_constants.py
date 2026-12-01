"""Arithmetic on the constants that Guritanu et al. (2004) print for Nb3Sn.

The sheet is ``validation/audits/guritanu_2004.md``. Run it from the repository root with the
system Python alone::

    python3 -I validation/audits/guritanu_2004_checks/printed_constants.py

Everything marked "printed" is copied from the arXiv preprint cond-mat/0403590v2
(``.reference/papers/guritanu_2004_nb3sn_specific_heat.pdf``), with the PDF page it is on:

p. 3:  "one gat is 1/4 of a mol, i.e. 99.5 g of Nb3Sn".
p. 4:  nominal composition Nb0.746Sn0.254, X-ray density 8.91 g/cm3, a = 5.293 A at room
       temperature.
p. 6:  C_n(T) = gamma T + beta_3 T**3 + beta_5 T**5 "for T < 22 K"; jump 34 mJ/(K2 gat);
       Theta_D(0) = 234 K and Theta_D(200 K) ~ 350 K.
p. 7:  gamma = 13.7 mJ/(K2 gat), beta_3 = 0.152 mJ/(K4 gat), beta_5 = -0.077 uJ/(K6 gat),
       Theta_D(0) = (12 R pi**4 / (5 beta_3))**(1/3).
p. 17: Table I.

Not from the source: the gas constant, the Avogadro constant, the flux quantum and mu_0
(CODATA 2022), and the standard atomic weights of Nb and Sn (IUPAC, written from memory).
The three constants and the density of PROCESS are copied from
``.reference/PROCESS/process/models/tfcoil/quench.py`` (lines 276 to 283) and
``.reference/PROCESS/process/core/constants.py`` (line 328) at commit ab6f6ab7.

It prints each derived number beside the printed one. It takes nothing from ``bforge``.
"""

import math
import sys

GAS_CONSTANT = 8.314462618  # J/(mol K)
AVOGADRO = 6.02214076e23  # 1/mol
FLUX_QUANTUM = 2.067833848e-15  # Wb
MU_0 = 1.25663706127e-6  # H/m
ATOMIC_WEIGHT_NB = 92.90637  # g/mol
ATOMIC_WEIGHT_SN = 118.710  # g/mol

GAMMA = 13.7e-3  # J/(K2 gat), printed
BETA_3 = 0.152e-3  # J/(K4 gat), printed
BETA_5 = -0.077e-6  # J/(K6 gat), printed
GRAM_ATOM_MASS = 99.5e-3  # kg/gat, printed
THETA_0_TEXT, THETA_0_TABLE = 234.0, 233.7  # K, printed
LATTICE_PARAMETER = 5.293e-10  # m, room temperature, printed
XRAY_DENSITY = 8910.0  # kg/m3, printed
ATOMIC_VOLUME_10K = 11.085e-6  # m3/gat, printed (Table I)
JUMP_OVER_TC = 34.0e-3  # J/(K2 gat), the printed jump of C divided by Tc
TIN_FRACTION = 0.254  # printed
UPPER_CRITICAL_FIELD, THERMODYNAMIC_FIELD = 25.0, 0.52  # T, printed (Table I)
COHERENCE_LENGTH, PENETRATION_DEPTH, KAPPA = 36e-10, 1240e-10, 34.0  # m, m, -, printed

PROCESS_GAMMA = 0.1  # J/(kg K2)
PROCESS_BETA = 0.001  # J/(kg K4)
PROCESS_CP_300 = 210.0  # J/(kg K)
PROCESS_DENSITY = 8040.0  # kg/m3
ATOMS_PER_CELL = 8


def write(line: str) -> None:
    """Write one line to standard output."""
    sys.stdout.write(line + "\n")


def normal_state(temperature: float) -> float:
    """Return the printed gamma T + beta_3 T**3 + beta_5 T**5 in J/(K gat)."""
    return GAMMA * temperature + BETA_3 * temperature**3 + BETA_5 * temperature**5


def debye_temperature(beta: float) -> float:
    """Return (12 R pi**4 / (5 beta))**(1/3) in K for beta in J/(K4 gat)."""
    return (12.0 * GAS_CONSTANT * math.pi**4 / (5.0 * beta)) ** (1.0 / 3.0)


def print_debye() -> None:
    """Print the Debye temperature that the printed beta_3 gives."""
    write("Debye temperature at T -> 0")
    write(f"  from printed beta_3: {debye_temperature(BETA_3):.1f} K (printed 234 and 233.7 +- 2)")
    for theta in (THETA_0_TEXT, THETA_0_TABLE):
        beta = 12.0 * GAS_CONSTANT * math.pi**4 / (5.0 * theta**3)
        write(f"  beta_3 from Theta_D(0) = {theta} K: {beta * 1e3:.4f} mJ/(K4 gat) (printed 0.152)")


def print_mass_and_density() -> None:
    """Print the mass of a gram-atom and the densities that the printed lattice gives."""
    stoichiometric = (3.0 * ATOMIC_WEIGHT_NB + ATOMIC_WEIGHT_SN) / 4.0
    nominal = (1.0 - TIN_FRACTION) * ATOMIC_WEIGHT_NB + TIN_FRACTION * ATOMIC_WEIGHT_SN
    volume_293 = LATTICE_PARAMETER**3 * AVOGADRO / ATOMS_PER_CELL
    write("Mass of a gram-atom and density")
    write(f"  Nb3Sn / 4: {stoichiometric:.3f} g; Nb0.746Sn0.254: {nominal:.3f} g (printed 99.5 g)")
    write(f"  atomic volume from a = 5.293 A: {volume_293 * 1e6:.3f} cm3/gat")
    for label, mass in (("Nb3Sn", stoichiometric), ("Nb0.746Sn0.254", nominal), ("99.5 g", 99.5)):
        write(
            f"  X-ray density, {label}: {mass * 1e-3 / volume_293:.0f} kg/m3 at room temperature,"
            f" {mass * 1e-3 / ATOMIC_VOLUME_10K:.0f} kg/m3 with V_gat(10 K) (printed 8910)"
        )
    write(f"  98.3 % of 8910: {0.983 * XRAY_DENSITY:.0f} kg/m3")
    write(f"  PROCESS density / printed X-ray density: {PROCESS_DENSITY / XRAY_DENSITY:.3f}")


def print_unit_conversion() -> None:
    """Print the printed constants per kg and the constants of PROCESS per gram-atom."""
    write("Printed constants per kg (99.5 g per gat), beside those of PROCESS")
    write(
        f"  gamma: {GAMMA / GRAM_ATOM_MASS:.4f} J/(kg K2); PROCESS {PROCESS_GAMMA}"
        f" = {PROCESS_GAMMA * GRAM_ATOM_MASS * 1e3:.2f} mJ/(K2 gat),"
        f" ratio {PROCESS_GAMMA * GRAM_ATOM_MASS / GAMMA:.3f}"
    )
    write(
        f"  beta_3: {BETA_3 / GRAM_ATOM_MASS:.3e} J/(kg K4); PROCESS {PROCESS_BETA}"
        f" = {PROCESS_BETA * GRAM_ATOM_MASS * 1e3:.4f} mJ/(K4 gat),"
        f" ratio {PROCESS_BETA * GRAM_ATOM_MASS / BETA_3:.3f},"
        f" Debye temperature {debye_temperature(PROCESS_BETA * GRAM_ATOM_MASS):.0f} K"
    )
    write(f"  beta_5: {BETA_5 / GRAM_ATOM_MASS:.3e} J/(kg K6); PROCESS has none")
    dulong_petit = 3.0 * GAS_CONSTANT
    write(
        f"  3R = {dulong_petit:.3f} J/(K gat) = {dulong_petit / GRAM_ATOM_MASS:.1f} J/(kg K);"
        f" PROCESS cp_300 = {PROCESS_CP_300 * GRAM_ATOM_MASS:.2f} J/(K gat)"
        f" = {PROCESS_CP_300 * GRAM_ATOM_MASS / dulong_petit:.3f} of 3R"
    )
    write(
        f"  1 J/(K gat) = {1.0 / GRAM_ATOM_MASS:.3f} J/(kg K)"
        f" = {XRAY_DENSITY / GRAM_ATOM_MASS:.0f} J/(m3 K) with 8910 kg/m3"
        f" = {1.0 / ATOMIC_VOLUME_10K:.0f} J/(m3 K) with V_gat(10 K)"
    )


def print_polynomial() -> None:
    """Print the printed normal-state polynomial and where it turns over and vanishes."""
    write("Printed C_n = gamma T + beta_3 T^3 + beta_5 T^5 (stated for T < 22 K)")
    for temperature in (4.2, 10.0, 17.8, 20.0, 22.0, 30.0, 40.0, 50.0):
        value = normal_state(temperature)
        write(
            f"  T = {temperature:5.1f} K: {value:8.4f} J/(K gat) = {value / GRAM_ATOM_MASS:8.3f}"
            f" J/(kg K), C_n/T = {value / temperature * 1e3:7.2f} mJ/(K2 gat)"
        )
    lattice_peak = math.sqrt(3.0 * BETA_3 / (5.0 * -BETA_5))
    lattice_zero = math.sqrt(BETA_3 / -BETA_5)
    discriminant = math.sqrt(BETA_3**2 - 4.0 * BETA_5 * GAMMA)
    total_zero = math.sqrt((BETA_3 + discriminant) / (2.0 * -BETA_5))
    write(f"  lattice term beta_3 T^3 + beta_5 T^5 is largest at {lattice_peak:.1f} K")
    write(f"  lattice term vanishes at {lattice_zero:.1f} K; C_n vanishes at {total_zero:.1f} K")
    write(f"  jump / (gamma Tc) = {JUMP_OVER_TC / GAMMA:.2f} (printed 2.5)")


def print_table_one() -> None:
    """Print the relations between the critical fields and lengths of Table I."""
    coherence = math.sqrt(FLUX_QUANTUM / (2.0 * math.pi * UPPER_CRITICAL_FIELD))
    lower_field = THERMODYNAMIC_FIELD * math.log(KAPPA) / (math.sqrt(2.0) * KAPPA)
    condensation = THERMODYNAMIC_FIELD**2 / (2.0 * MU_0) * ATOMIC_VOLUME_10K
    write("Table I")
    write(f"  xi from Hc2 = Phi_0 / (2 pi xi^2): {coherence * 1e10:.1f} A (printed 36)")
    write(f"  lambda / xi: {PENETRATION_DEPTH / COHERENCE_LENGTH:.1f} (printed 34)")
    write(f"  sqrt(2) kappa Hc: {math.sqrt(2.0) * KAPPA * THERMODYNAMIC_FIELD:.1f} T (printed 25)")
    write(f"  Hc ln(kappa) / (sqrt(2) kappa): {lower_field:.3f} T (printed 0.038)")
    write(f"  Hc^2 V_gat / (2 mu_0): {condensation:.3f} J/gat (not printed)")


def main() -> None:
    """Print every derived number beside the printed one."""
    print_debye()
    print_mass_and_density()
    print_unit_conversion()
    print_polynomial()
    print_table_one()


if __name__ == "__main__":
    main()
