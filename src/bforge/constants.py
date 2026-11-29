"""Physical constants in SI units."""

from typing import Final

MU_0: Final = 1.25663706127e-6
"""Vacuum permeability in H/m.

The CODATA 2022 recommended value (Mohr et al., Rev. Mod. Phys. 97, 025002 (2025),
DOI 10.1103/RevModPhys.97.025002). Since the 2019 redefinition of the SI it is a
measured quantity, not exactly ``4e-7 * pi``.
"""

KEV: Final = 1.602176634e-16
"""One kiloelectronvolt in J, exact.

The elementary charge is fixed at 1.602176634e-19 C by the 2019 definition of the SI.
A plasma temperature is given as the energy ``k_B T`` in J, so ``15 * KEV`` is a
temperature of 15 keV.
"""

YEAR: Final = 3.1536e7
"""One year of 8760 hours in s, which is 365 days.

This is the year of the cost model, which spreads the yearly costs of a plant over
the 8760 hours of a year (Sheffield and Spong, Fusion Sci. Technol. 70, 36 (2016),
DOI 10.13182/FST15-161, Eq. (A.20)). It is neither the Julian year of 365.25 days nor
the tropical year. A rate of 7.8% per year is ``0.078 / YEAR``.
"""

MEGAWATT_HOUR: Final = 3.6e9
"""One megawatt hour in J, exact.

Costs of energy are in US dollars per J, so multiplying one by ``MEGAWATT_HOUR`` gives
dollars per MWh, which is also the mill/kWh of older studies.
"""

_SPEED_OF_LIGHT: Final = 299792458.0
_DEUTERON_MASS: Final = 3.3435837768e-27
_TRITON_MASS: Final = 5.0073567512e-27
_ALPHA_PARTICLE_MASS: Final = 6.6446573450e-27
_NEUTRON_MASS: Final = 1.67492750056e-27
# CODATA 2022 mass of the electron, in kg, and its rest energy, in J.
_ELECTRON_MASS: Final = 9.1093837139e-31
_ELECTRON_REST_ENERGY: Final = _ELECTRON_MASS * _SPEED_OF_LIGHT**2
_PRODUCT_REST_ENERGY: Final = (_ALPHA_PARTICLE_MASS + _NEUTRON_MASS) * _SPEED_OF_LIGHT**2

DT_FUSION_ENERGY: Final = (
    _DEUTERON_MASS + _TRITON_MASS - _ALPHA_PARTICLE_MASS - _NEUTRON_MASS
) * _SPEED_OF_LIGHT**2
"""Energy released by one deuterium-tritium fusion reaction, in J (17.589 MeV).

The difference between the rest energies of the reactants and of the products,
D + T -> alpha + n, from the CODATA 2022 masses of the deuteron, the triton, the alpha
particle and the neutron, in kg (Mohr et al., Rev. Mod. Phys. 97, 025002 (2025),
DOI 10.1103/RevModPhys.97.025002).
"""

DT_NEUTRON_ENERGY: Final = (
    DT_FUSION_ENERGY
    * (DT_FUSION_ENERGY + 2.0 * _ALPHA_PARTICLE_MASS * _SPEED_OF_LIGHT**2)
    / (2.0 * (_PRODUCT_REST_ENERGY + DT_FUSION_ENERGY))
)
"""Kinetic energy of the neutron from one deuterium-tritium reaction, in J (14.03 MeV).

For reactants at rest, the two products carry the reaction energy ``Q`` and equal and
opposite momenta. With total energy ``M c**2`` equal to the rest energies of the
products plus ``Q``, the kinetic energy of the product of mass ``m_1``, the other
having mass ``m_2``, is ``Q (Q + 2 m_2 c**2) / (2 M c**2)`` (two-body decay; Particle
Data Group, Review of Particle Physics, "Kinematics", Phys. Rev. D 110, 030001 (2024),
DOI 10.1103/PhysRevD.110.030001). Section 9.1 of ``docs/validation.md`` compares it
with the value usually quoted.
"""

DT_ALPHA_ENERGY: Final = DT_FUSION_ENERGY - DT_NEUTRON_ENERGY
"""Kinetic energy of the alpha particle from one deuterium-tritium reaction, in J (3.56 MeV).

The remainder of `DT_FUSION_ENERGY` after `DT_NEUTRON_ENERGY`. Section 9.1 of
``docs/validation.md`` compares it with the value usually quoted.
"""
