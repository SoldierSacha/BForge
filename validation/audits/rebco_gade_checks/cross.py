"""Fig. 3.8 of Gade (2019) against Fig. 5.9 at their markers, for ``rebco_gade.md``.

The sheet is ``validation/audits/rebco_gade.md`` (section "Checked against the source
itself", "Figs. 3.8 and 3.9 against Fig. 5.9"). The markers are typed in from what
``fig38.py`` and ``fig38b.py`` (Fig. 3.8) and ``markers59.py`` (Fig. 5.9) of this folder
print. It reads no file and takes nothing from ``bforge``. Run it from the repository root::

    uv run python validation/audits/rebco_gade_checks/cross.py

It prints, at each temperature, the I_c of Fig. 3.8 over the J_c of Fig. 5.9 at each marker,
in mm^2, then the mean, smallest and largest of these ratios at 33 K and below, and the I_c
that Fig. 3.8 gives at 4.2 and 14 K, at 13.27 and 13.5 T, read linearly between markers.
"""

import sys

import numpy as np

# Temperature in K: (field in T, I_c in kA) of the markers of Fig. 3.8.
FIG_3_8_MARKERS = {
    4.2: [
        (2.00, 193.4),
        (3.03, 159.7),
        (4.00, 141.0),
        (6.00, 115.0),
        (8.00, 99.3),
        (10.00, 88.6),
        (12.00, 80.3),
        (14.00, 73.1),
        (14.99, 70.1),
    ],
    14.0: [
        (1.03, 198.1),
        (2.00, 141.0),
        (3.01, 115.0),
        (4.02, 98.3),
        (6.02, 80.1),
        (8.00, 69.9),
        (10.00, 60.4),
        (12.00, 55.1),
        (14.00, 49.3),
        (15.01, 47.1),
    ],
    22.0: [(1.01, 147.3), (2.00, 102.7), (4.00, 75.5), (14.00, 35.7), (14.99, 34.2)],
    33.0: [(0.51, 137.6), (1.01, 94.9), (4.02, 50.2)],
    50.0: [
        (1.52, 44.2),
        (2.02, 37.4),
        (3.03, 31.8),
        (4.02, 27.7),
        (5.01, 23.8),
        (6.00, 21.4),
        (8.00, 17.0),
        (10.00, 13.8),
        (12.05, 10.7),
        (14.04, 8.3),
        (16.05, 6.3),
        (18.02, 5.3),
    ],
}
# Temperature in K: (field in T, J_c in A/m^2) of the markers of Fig. 5.9 at the same fields.
FIG_5_9_MARKERS = {
    4.2: [
        (2.00, 1.02e11),
        (3.02, 8.38e10),
        (4.00, 7.41e10),
        (6.00, 6.04e10),
        (8.00, 5.23e10),
        (9.98, 4.68e10),
        (12.00, 4.21e10),
        (14.00, 3.86e10),
        (15.00, 3.69e10),
    ],
    14.0: [
        (1.02, 1.04e11),
        (2.01, 7.38e10),
        (3.02, 6.06e10),
        (4.02, 5.17e10),
        (6.01, 4.23e10),
        (8.01, 3.68e10),
        (10.00, 3.17e10),
        (12.00, 2.9e10),
        (14.00, 2.59e10),
        (15.00, 2.48e10),
    ],
    22.0: [(1.03, 7.75e10), (2.02, 5.4e10), (4.02, 3.97e10), (14.01, 1.89e10), (15.02, 1.81e10)],
    33.0: [(0.50, 7.26e10), (0.99, 5e10), (4.00, 2.65e10)],
    50.0: [
        (1.51, 2.29e10),
        (2.01, 1.96e10),
        (3.01, 1.65e10),
        (4.00, 1.44e10),
        (5.01, 1.25e10),
        (6.00, 1.11e10),
        (8.00, 8.96e9),
        (9.99, 7.18e9),
        (12.03, 5.55e9),
        (14.02, 4.32e9),
        (16.03, 3.39e9),
        (18.01, 2.72e9),
    ],
}
# Fields at which Fig. 3.8 is read, in T, and the temperatures of its curves read there, in K.
READ_FIELDS = (13.27, 13.5)
READ_TEMPERATURES = (4.2, 14.0)


def area_ratios(conductor_temperature: float) -> list[float]:
    """Return the I_c of Fig. 3.8 over the J_c of Fig. 5.9 at each marker of a temperature.

    Parameters
    ----------
    conductor_temperature : float
        Temperature of the markers, in K.

    Returns
    -------
    list[float]
        Ratio at each marker, in mm^2.
    """
    return [
        critical_current * 1e3 / critical_current_density * 1e6
        for (_, critical_current), (_, critical_current_density) in zip(
            FIG_3_8_MARKERS[conductor_temperature],
            FIG_5_9_MARKERS[conductor_temperature],
            strict=True,
        )
    ]


def print_fig_3_8_at(peak_coil_field: float) -> None:
    """Print the I_c of the 4.2 and 14 K curves of Fig. 3.8 at a field.

    Parameters
    ----------
    peak_coil_field : float
        Field at which the curves are read, in T.
    """
    sys.stdout.write(f"Fig 3.8 read at {peak_coil_field} T (linear between markers):\n")
    for conductor_temperature in READ_TEMPERATURES:
        fields, currents = zip(*FIG_3_8_MARKERS[conductor_temperature], strict=True)
        current = np.interp(peak_coil_field, fields, currents)
        sys.stdout.write(f"   {conductor_temperature} K: {current:.1f} kA\n")


def main() -> None:
    """Print the ratios of Fig. 3.8 to Fig. 5.9 and Fig. 3.8 read at 13.27 and 13.5 T."""
    low_temperature_ratios: list[float] = []
    for conductor_temperature in FIG_3_8_MARKERS:
        ratios = area_ratios(conductor_temperature)
        if conductor_temperature < 50:
            low_temperature_ratios.extend(ratios)
        listed = ", ".join(f"{ratio:.3f}" for ratio in ratios)
        sys.stdout.write(f"{conductor_temperature} K: Fig3.8 Ic / Fig5.9 Jc (mm2): {listed}\n")
    sys.stdout.write(
        f"T <= 33 K: mean {np.mean(low_temperature_ratios):.3f} mm2, "
        f"min {min(low_temperature_ratios):.3f}, max {max(low_temperature_ratios):.3f}\n"
    )
    for peak_coil_field in READ_FIELDS:
        print_fig_3_8_at(peak_coil_field)


if __name__ == "__main__":
    main()
