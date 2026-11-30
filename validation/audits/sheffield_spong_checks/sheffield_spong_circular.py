"""BForge's circular coil volumes on the reference reactor of Sheffield and Spong (2016).

For ``validation/audits/sheffield_spong.md``. The circular forms are re-implemented from
BForge's docstrings, without importing ``bforge``, and evaluated on the reactor of Table
VIII with 24 coils, for three choices of the single coil minor radius a_c: the rms
abar_c of Eq. (27), the arithmetic mean and the area-equivalent mean of the two
semi-axes. Run it from the repository root::

    uv run python validation/audits/sheffield_spong_checks/sheffield_spong_circular.py

For each choice it prints a_c in m and the coil, structure, shield and fusion-island
volumes in m^3 with their difference from Table IX in %, then the coil thickness and the
two semi-axes in m. The sheet reports what it prints.
"""

import sys
from math import pi, sqrt

# Reference reactor of Table VIII: wall half-width a_w and half-height b_w, inner and
# outer shield and gaps Delta_bsg1 and Delta_bsg2, and major radius R, in m; plasma field
# B and maximum coil field B_m, in T.
WALL_HALF_WIDTH = 3.2445
WALL_HALF_HEIGHT = 8.11125
INNER_SHIELD_GAPS = 1.2
OUTER_SHIELD_GAPS = 1.8
MAJOR_RADIUS = 20.0
PLASMA_FIELD = 8.17
PEAK_COIL_FIELD = 15.42

# Major radius R_c of the coils, in m; total area A_c of all coils, in m^2, from (A.1) and
# (A.2); the number of coils that the source's volumes need; the coil thickness ct, in m;
# the semi-axes a_c and b_c of Eqs. (25) and (26), in m; and (B_m/12)^1.5 of (A.4).
COIL_MAJOR_RADIUS = MAJOR_RADIUS + 0.5 * (OUTER_SHIELD_GAPS - INNER_SHIELD_GAPS)
COIL_AREA = 5 * PLASMA_FIELD * MAJOR_RADIUS / (35 * (12 / PEAK_COIL_FIELD) ** 0.8)
COIL_COUNT = 24.0
COIL_THICKNESS = sqrt(0.5 * COIL_AREA / COIL_COUNT)
COIL_HALF_WIDTH = 0.5 * (
    INNER_SHIELD_GAPS + 2 * WALL_HALF_WIDTH + OUTER_SHIELD_GAPS + COIL_THICKNESS
)
COIL_HALF_HEIGHT = 0.5 * (2 * WALL_HALF_HEIGHT + 2 * OUTER_SHIELD_GAPS + COIL_THICKNESS)
STRUCTURE_RATIO = (PEAK_COIL_FIELD / 12) ** 1.5

# Blanket volume of the source's (A.7), 0.5 m thick, in m^3.
SOURCE_BLANKET_VOLUME = (
    2
    * pi**2
    * MAJOR_RADIUS
    * ((WALL_HALF_WIDTH + 0.5) * (WALL_HALF_HEIGHT + 0.5) - WALL_HALF_WIDTH * WALL_HALF_HEIGHT)
)

# Volumes of Table IX, in m^3.
TABLE_IX = {"Vmc": 5739, "Vst": 5956, "Vsg": 6120, "VFI": 44796}

# Volume-equivalent circular wall radius, in m.
WALL_RADIUS = sqrt(WALL_HALF_WIDTH * WALL_HALF_HEIGHT)

# The three choices of a single coil minor radius, in m.
COIL_MINOR_RADII = (
    ("rms (Eq. 27 abar_c)", sqrt((COIL_HALF_WIDTH**2 + COIL_HALF_HEIGHT**2) / 2)),
    ("arithmetic (ac+bc)/2", 0.5 * (COIL_HALF_WIDTH + COIL_HALF_HEIGHT)),
    ("area-equivalent sqrt(ac bc)", sqrt(COIL_HALF_WIDTH * COIL_HALF_HEIGHT)),
)


def circular_volumes(coil_minor_radius: float) -> dict[str, float]:
    """Return the coil, structure, shield and fusion-island volumes of the circular forms.

    Parameters
    ----------
    coil_minor_radius : float
        The single minor radius a_c of the coils, in m.

    Returns
    -------
    dict[str, float]
        The volumes V_mc, V_st, V_sg and V_FI, in m^3, with the keys of ``TABLE_IX``.
    """
    coil_volume = 1.6 * COIL_AREA * (1 + STRUCTURE_RATIO) * 2 * pi * coil_minor_radius
    structure_volume = (
        2
        * pi**2
        * COIL_MAJOR_RADIUS
        * ((coil_minor_radius + COIL_THICKNESS) ** 2 - (coil_minor_radius - COIL_THICKNESS) ** 2)
        - coil_volume / 1.6
    )
    shield_volume = (
        2 * pi**2 * COIL_MAJOR_RADIUS * (coil_minor_radius - 0.5 * COIL_THICKNESS) ** 2
        - 2 * pi**2 * MAJOR_RADIUS * WALL_RADIUS**2
        - SOURCE_BLANKET_VOLUME
    )
    fusion_island_volume = (
        pi
        * (COIL_MAJOR_RADIUS + coil_minor_radius + 0.5 * COIL_THICKNESS) ** 2
        * 2
        * (coil_minor_radius + 0.5 * COIL_THICKNESS)
    )
    return {
        "Vmc": coil_volume,
        "Vst": structure_volume,
        "Vsg": shield_volume,
        "VFI": fusion_island_volume,
    }


def main() -> None:
    """Print the circular volumes for each choice of a_c beside Table IX."""
    for label, coil_minor_radius in COIL_MINOR_RADII:
        volumes = circular_volumes(coil_minor_radius)
        differences = ", ".join(
            f"{name} {volume:.0f} ({100 * (volume - TABLE_IX[name]) / TABLE_IX[name]:+.1f}%)"
            for name, volume in volumes.items()
        )
        sys.stdout.write(f"a_c = {coil_minor_radius:.3f} m [{label}]: {differences}\n")
    sys.stdout.write(
        f"ct {COIL_THICKNESS:.4f}, ac {COIL_HALF_WIDTH:.3f}, bc {COIL_HALF_HEIGHT:.3f}\n"
    )


if __name__ == "__main__":
    main()
