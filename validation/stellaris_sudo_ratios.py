"""The Sudo ratios of Table 5 of Lion et al. (2025) from its own numbers, for section 2.3.

Run it with the project's interpreter, from the root of the repository::

    uv run python validation/stellaris_sudo_ratios.py

J. Lion et al., Fusion Eng. Des. 214, 114868 (2025), DOI 10.1016/j.fusengdes.2025.114868,
print in their Table 5 the ratio of the volume-averaged electron density to the Sudo
limit, 1.00 at design point A and 1.55 at point B, without saying with which power or on
which average of the density they evaluate the limit. This script evaluates the limit of
S. Sudo et al., Nucl. Fusion 30, 11 (1990), DOI 10.1088/0029-5515/30/1/002, Eq. (17), at
the field, major radius and minor radius of Table 5 with each power that the paper
prints or that its balance gives, and prints the ratio that each gives:

- with the published volume-averaged electron density over the limit;
- with the limit converted to one on the volume average, by multiplying it by the volume
  average of the electron density over its average along a chord through the axis, as a
  code that takes the limit on the line average and compares a volume average with it
  would. The ratio then rises by the line average over the volume average.

That ratio of the averages is taken for the profiles of the paper: the fuel on its
Eq. (3) with the exponent 0.35, the temperatures on the exponent 1.2, and the helium ash
on the profile of the reaction rate of its Eq. (A.5), scaled to its published peak, as
section 2.1 of ``docs/validation.md`` takes it. The reaction rate takes the reactivity of
``bforge.deuterium_tritium_reactivity``. Nothing else is taken from ``bforge``, and the
plant is not evaluated. The integral of the reaction rate over the profiles is that of
``bforge.fusion_power``, so the plant's fusion power at a point follows from the volume
average printed here.

It also prints the limit and the power that the published ratio implies, with the range
that the rounding of the ratio to two decimals allows, for the limit of Eq. (17) and for
that limit converted to one on the volume average. Every number is held and printed in SI
units: Eq. (17), which takes the power in MW and gives the density in 1e20 m^-3, is
converted where it is evaluated.
"""

import math
import sys

import numpy as np

from bforge import KEV, deuterium_tritium_reactivity

MEGAWATT = 1.0e6
MEGAJOULE = 1.0e6
# The unit of density of Eq. (17) of Sudo et al., in m^-3.
SUDO_DENSITY_UNIT = 1.0e20
MAJOR_RADIUS = 12.74
MINOR_RADIUS = 1.3
MAGNETIC_FIELD_STRENGTH = 9.0
PLASMA_SURFACE_AREA = 327.0
ALPHA_HEATING_FRACTION = 0.95
# The alpha power over the fusion power: the 3.5 MeV of the alpha particle (p. 5 and
# Appendix A) over the 17.5 MeV per reaction that the tritium burn rate of Table 5 gives,
# 416.57 g/day at 2700 MW, as section 2 of docs/validation.md takes it.
ALPHA_POWER_FRACTION = 0.2
DENSITY_PEAKING = 0.35
TEMPERATURE_PEAKING = 1.2
MIDPOINT_COUNT = 400000
# The largest error of a ratio of Table 5, which is rounded to two decimals.
RATIO_ROUNDING = 0.005
# Table 5, in SI units: densities in m^-3, the peak ion temperature in J, the energy in J,
# the confinement time in s, powers in W and the power per surface area in W/m^2.
DESIGN_POINTS = {
    "A": {
        "ratio": 1.00,
        "volume_averaged_electron_density": 3.17e20,
        "peak_fuel_density": 3.92e20,
        "peak_helium_density": 0.56e20,
        "peak_ion_temperature": 14.63 * KEV,
        "thermal_energy": 504.65 * MEGAJOULE,
        "confinement_time": 1.46,
        "fusion_power": 2700.0 * MEGAWATT,
        "auxiliary_heating_power": 0.0,
        "power_per_surface_area": 1.18 * MEGAWATT,
    },
    "B": {
        "ratio": 1.55,
        "volume_averaged_electron_density": 4.21e20,
        "peak_fuel_density": 5.20e20,
        "peak_helium_density": 0.83e20,
        "peak_ion_temperature": 11.64 * KEV,
        "thermal_energy": 533.14 * MEGAJOULE,
        "confinement_time": 1.99,
        "fusion_power": 2700.0 * MEGAWATT,
        "auxiliary_heating_power": 14.77 * MEGAWATT,
        "power_per_surface_area": 0.91 * MEGAWATT,
    },
}


def sudo_limit(power: float) -> float:
    """Return the Sudo limit of Eq. (17) of Sudo et al. (1990) at the size of Table 5.

    The limit is 0.25 (P B / (a^2 R))^(1/2) in 1e20 m^-3, with the power P in MW, the
    field B in T and the minor and major radii a and R in m.

    Parameters
    ----------
    power : float
        Power given to the limit, in W.

    Returns
    -------
    float
        The limit on the line-averaged electron density, in m^-3.
    """
    power_in_megawatts = power / MEGAWATT
    return (
        0.25
        * SUDO_DENSITY_UNIT
        * math.sqrt(power_in_megawatts * MAGNETIC_FIELD_STRENGTH / (MAJOR_RADIUS * MINOR_RADIUS**2))
    )


def power_of_limit(limit: float) -> float:
    """Return the power at which ``sudo_limit`` gives a limit: the inverse of that function.

    Parameters
    ----------
    limit : float
        The limit on the line-averaged electron density, in m^-3.

    Returns
    -------
    float
        The power, in W.
    """
    power_in_megawatts = (
        (limit / (0.25 * SUDO_DENSITY_UNIT)) ** 2
        * MAJOR_RADIUS
        * MINOR_RADIUS**2
        / MAGNETIC_FIELD_STRENGTH
    )
    return power_in_megawatts * MEGAWATT


def electron_density(point: dict[str, float], profile_variable: np.ndarray) -> np.ndarray:
    """Return the electron density of a design point on its profiles.

    Parameters
    ----------
    point : dict[str, float]
        One of ``DESIGN_POINTS``.
    profile_variable : np.ndarray
        One minus the square of the normalised radius, dimensionless.

    Returns
    -------
    np.ndarray
        The electron density of the fuel and of the helium ash, with two electrons to each
        helium nucleus, in m^-3.
    """
    ion_temperature = point["peak_ion_temperature"] * profile_variable**TEMPERATURE_PEAKING
    fuel_density = point["peak_fuel_density"] * profile_variable**DENSITY_PEAKING
    reaction_rate = profile_variable ** (2.0 * DENSITY_PEAKING) * np.asarray(
        deuterium_tritium_reactivity(ion_temperature)
    )
    peak_reaction_rate = float(deuterium_tritium_reactivity(point["peak_ion_temperature"]))
    helium_density = point["peak_helium_density"] * reaction_rate / peak_reaction_rate
    return fuel_density + 2.0 * helium_density


def ratio_of_averages(point: dict[str, float]) -> tuple[float, float]:
    """Return the volume average of the electron density and its line average over it.

    Both are midpoint sums: over the normalised radius for the average along a chord
    through the axis, and over its square, in which the volume is uniform, for the
    volume average.

    Parameters
    ----------
    point : dict[str, float]
        One of ``DESIGN_POINTS``.

    Returns
    -------
    tuple[float, float]
        The volume-averaged electron density, in m^-3, and the line average over the
        volume average, dimensionless.
    """
    midpoints = (np.arange(MIDPOINT_COUNT) + 0.5) / MIDPOINT_COUNT
    line_average = float(np.mean(electron_density(point, 1.0 - midpoints**2)))
    volume_average = float(np.mean(electron_density(point, 1.0 - midpoints)))
    return volume_average, line_average / volume_average


def powers_of_the_paper(point: dict[str, float]) -> dict[str, float]:
    """Return each power that the paper prints or that its balance gives, by its label.

    Parameters
    ----------
    point : dict[str, float]
        One of ``DESIGN_POINTS``.

    Returns
    -------
    dict[str, float]
        The absorbed power of the balance of Eq. (A.2) of the paper, the power lost by
        transport and the power through the plasma surface, in W.
    """
    absorbed_power = (
        ALPHA_HEATING_FRACTION * point["fusion_power"] * ALPHA_POWER_FRACTION
        + point["auxiliary_heating_power"]
    )
    return {
        "absorbed, f_alpha P_alpha + P_aux": absorbed_power,
        "lost by transport, W / tau_E": point["thermal_energy"] / point["confinement_time"],
        "through the surface, (P / S) S": point["power_per_surface_area"] * PLASMA_SURFACE_AREA,
    }


def main() -> None:
    """Print, for each design point, the implied limit and the ratio of each power."""
    for name, point in DESIGN_POINTS.items():
        density = point["volume_averaged_electron_density"]
        implied_limit = density / point["ratio"]
        highest_limit = density / (point["ratio"] - RATIO_ROUNDING)
        lowest_limit = density / (point["ratio"] + RATIO_ROUNDING)
        volume_average, line_over_volume = ratio_of_averages(point)
        sys.stdout.write(
            f"Point {name}: implied limit {implied_limit:.4e} ({lowest_limit:.4e} to "
            f"{highest_limit:.4e}) m^-3, at {power_of_limit(implied_limit):.4e} W "
            f"({power_of_limit(lowest_limit):.4e} to {power_of_limit(highest_limit):.4e}); "
            f"volume average on the profiles {volume_average:.4e} m^-3, "
            f"line average over volume average {line_over_volume:.4f}; the limit converted "
            f"to the volume average is at "
            f"{power_of_limit(implied_limit * line_over_volume):.4e} W "
            f"({power_of_limit(lowest_limit * line_over_volume):.4e} to "
            f"{power_of_limit(highest_limit * line_over_volume):.4e})\n"
        )
        for label, power in powers_of_the_paper(point).items():
            ratio = density / sudo_limit(power)
            sys.stdout.write(
                f"  {label}: {power:.4e} W, ratio {ratio:.4f}, "
                f"with the limit converted to the volume average {ratio * line_over_volume:.4f}\n"
            )


if __name__ == "__main__":
    main()
