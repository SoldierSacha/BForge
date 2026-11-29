"""Critical current density of REBCO by PROCESS, for section 8.2 of ``docs/validation.md``.

Run it with the PROCESS of ``tools/setup_reference.sh``::

    .reference/process_env/bin/python validation/process_rebco.py

It prints, for each of eight points, the temperature in K, the field in T, the critical
current density in A/m^2 and whether PROCESS takes the point to be in the range of its
fit. ``tests/test_magnets.py`` holds the printed values.
"""

import sys

from process.models.superconductors import SuperconductorModel, jcrit_rebco

# Temperature in K and field in T.
POINTS = [
    (4.2, 0.5),
    (4.2, 5.0),
    (4.2, 15.0),
    (20.0, 5.0),
    (20.0, 15.0),
    (50.0, 10.0),
    (65.0, 5.0),
    (72.0, 10.0),
]


def main() -> None:
    """Print the critical current density of PROCESS at each point."""
    model = SuperconductorModel.CROCO_REBCO
    for conductor_temperature, peak_coil_field in POINTS:
        critical_current_density, is_in_range, _, _ = jcrit_rebco(
            conductor_temperature,
            peak_coil_field,
            model.temp_crit_zero_field_strain,
            model.b_crit_zero_field_strain,
        )
        sys.stdout.write(
            f"{conductor_temperature} {peak_coil_field} "
            f"{float(critical_current_density)!r} {is_in_range}\n"
        )


if __name__ == "__main__":
    main()
