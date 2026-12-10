"""Reactivity of deuterium and tritium by cfspopcon, for section 16 of ``docs/validation.md``.

Run it with the cfspopcon of ``tools/setup_reference.sh``::

    .reference/cfspopcon_env/bin/python validation/cfspopcon_reactivity.py

It prints, for each of eight ion temperatures, the temperature in keV and the reactivity
in m^3/s that ``DTFusionBoschHale.calc_rate_coefficient`` of cfspopcon gives, which takes
the temperature in keV and returns the reactivity in cm^3/s. ``tests/test_fusion.py``
holds the printed values.
"""

import sys
from importlib.metadata import version

from cfspopcon.formulas.fusion_power.fusion_data import DTFusionBoschHale
from cfspopcon.unit_handling import Quantity, ureg

CFSPOPCON_VERSION = "9.0.2"

# Ion temperatures in keV.
ION_TEMPERATURES = [0.2, 1.0, 5.0, 10.0, 20.0, 50.0, 64.0, 100.0]


def main() -> None:
    """Print the reactivity of cfspopcon at each ion temperature, in m^3/s.

    Raises
    ------
    RuntimeError
        If the installed cfspopcon is not the version of ``tools/setup_reference.sh``.
    """
    installed_version = version("cfspopcon")
    if installed_version != CFSPOPCON_VERSION:
        message = f"cfspopcon {installed_version} is installed, not {CFSPOPCON_VERSION}"
        raise RuntimeError(message)
    for ion_temperature in ION_TEMPERATURES:
        reactivity = DTFusionBoschHale.calc_rate_coefficient(Quantity(ion_temperature, ureg.keV))
        reactivity_in_si = reactivity.to(ureg.m**3 / ureg.s).magnitude
        sys.stdout.write(f"{ion_temperature} {float(reactivity_in_si)!r}\n")


if __name__ == "__main__":
    main()
