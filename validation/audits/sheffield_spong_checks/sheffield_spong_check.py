"""Printed equations of Sheffield and Spong (2016) with its printed constants.

For ``validation/audits/sheffield_spong.md``. It evaluates the volumes of Appendix A, the
coil geometry of Eqs. (25) to (29), the capital costs of (A.10) to (A.11), the yearly
costs of (A.14) to (A.19) and the cost of electricity of (A.20) to (A.22) on the reference
reactor of Table VIII, and compares them with Tables IX and X and with Sec. IV.A. It is
plain Python and takes nothing from ``bforge``. Run it from the repository root::

    uv run python validation/audits/sheffield_spong_checks/sheffield_spong_check.py

It prints each computed value beside the number the source prints. Lengths are in m,
volumes in m^3, powers in MW, costs in $M and yearly costs in $M/yr, as in the source;
the cost of electricity is in mill/kWh. The sheet reports what it prints.
"""

import sys
from math import pi, sqrt
from typing import NamedTuple

# Reference reactor of Table VIII (p. 10): major and minor radius in m, ratio of the wall
# radius to the minor radius, average ellipticity kappa_1, plasma field B and maximum coil
# field B_m in T, inner and outer shield and gaps Delta_bsg1 and Delta_bsg2 in m, and the
# total, net electric and auxiliary power P_t, P_e and P_aux in MW.
MAJOR_RADIUS = 20.0
MINOR_RADIUS = 3.09
WALL_TO_MINOR_RADIUS = 1.05
ELLIPTICITY = 2.5
PLASMA_FIELD = 8.17
PEAK_COIL_FIELD = 15.42
INNER_SHIELD_GAPS = 1.20
OUTER_SHIELD_GAPS = 1.80
TOTAL_POWER = 13190.0
NET_ELECTRIC_POWER = 5946.0
AUXILIARY_POWER = 350.0

# Half-width a_w and half-height b_w = kappa_1 a_w of the wall, in m.
WALL_HALF_WIDTH = WALL_TO_MINOR_RADIUS * MINOR_RADIUS
WALL_HALF_HEIGHT = ELLIPTICITY * WALL_HALF_WIDTH

# Thickness of the blanket with its first wall in (A.7), in m.
BLANKET_THICKNESS = 0.50

# Major radius R_c of the coils (Eq. 28), in m.
COIL_MAJOR_RADIUS = MAJOR_RADIUS + 0.5 * (OUTER_SHIELD_GAPS - INNER_SHIELD_GAPS)

# Winding-pack current density J_c of (A.1) in MA/m^2, total area A_c of all coils of (A.2)
# in m^2, and the ratio (B_m/12)^1.5 of local structure to coil area of (A.4).
COIL_CURRENT_DENSITY = 35 * (12 / PEAK_COIL_FIELD) ** 0.8
COIL_AREA = 5 * PLASMA_FIELD * MAJOR_RADIUS / COIL_CURRENT_DENSITY
STRUCTURE_RATIO = (PEAK_COIL_FIELD / 12) ** 1.5

# R_maxc of Eq. (29), R - a_w - Delta_bsg1, in m.
INNER_COIL_RADIUS = MAJOR_RADIUS - WALL_HALF_WIDTH - INNER_SHIELD_GAPS

# Volumes of Table IX, in m^3.
TABLE_IX_COIL_VOLUME = 5739
TABLE_IX_STRUCTURE_VOLUME = 5956
TABLE_IX_BLANKET_VOLUME = 2343
TABLE_IX_SHIELD_VOLUME = 6120
TABLE_IX_FUSION_ISLAND_VOLUME = 44796

# Numbers of coils at which Eq. (29) is evaluated, and at which the geometry is printed.
EQ_29_COIL_COUNTS = (12, 15, 18, 20, 21, 24, 30, 40, 50)
GEOMETRY_COIL_COUNTS = (18, 21, 24)

# ARIES-CS inputs of Sec. III.B.1: a_w, b_w, Delta_bsg1, Delta_bsg2 and ct, in m.
ARIES_CS_WALL_HALF_WIDTH = 0.875
ARIES_CS_WALL_HALF_HEIGHT = 3.35
ARIES_CS_INNER_SHIELD_GAPS = 1.16
ARIES_CS_OUTER_SHIELD_GAPS = 1.64
ARIES_CS_COIL_THICKNESS = 0.194

# Unit costs of Table X: coils, structure, shield with gaps and blanket in $M/m^3, and
# auxiliary heating in $M/MW. Each cost is the unit cost times its Table IX volume.
COIL_UNIT_COST = 1.66
STRUCTURE_UNIT_COST = 0.36
SHIELD_UNIT_COST = 0.29
BLANKET_UNIT_COST = 0.75
HEATING_UNIT_COST = 5.3
COIL_COST = COIL_UNIT_COST * TABLE_IX_COIL_VOLUME
STRUCTURE_COST = STRUCTURE_UNIT_COST * TABLE_IX_STRUCTURE_VOLUME
SHIELD_COST = SHIELD_UNIT_COST * TABLE_IX_SHIELD_VOLUME
BLANKET_COST = BLANKET_UNIT_COST * TABLE_IX_BLANKET_VOLUME
HEATING_COST = HEATING_UNIT_COST * AUXILIARY_POWER

# Direct cost C_D of Sec. IV.A.3, in $M.
PRINTED_DIRECT_COST = 37525

# f_CAPO of Table A.I for a construction time Y of 6 years, F_CRO of Table A.II, and the
# availability f_av.
CAPITALIZATION_FACTOR = 1.075
CONSTRUCTION_YEARS = 6.0
FIXED_CHARGE_RATE = 0.078
AVAILABILITY = 0.85

# f_IND of (A.22); the factor 1 + F_CRO f_CAPO f_IND of (A.15); C_CO of (A.21) in $M.
INDIRECT_FACTOR = 1 + 0.5 * CONSTRUCTION_YEARS / 8
REPLACEMENT_FACTOR = 1 + FIXED_CHARGE_RATE * CAPITALIZATION_FACTOR * INDIRECT_FACTOR
CAPITAL_COST = PRINTED_DIRECT_COST * CAPITALIZATION_FACTOR * INDIRECT_FACTOR

# C_OM of (A.18) and C_lpp of (A.19), in $M/yr.
OPERATION_COST = 108 * (NET_ELECTRIC_POWER / 1200) ** 0.5
LARGE_PLANT_COST = 197 * NET_ELECTRIC_POWER / 4000

# C_F of Sec. IV.A.2, the sum of the printed C_ba, C_ta, C_aa and C_fa, in $M/yr.
PRINTED_YEARLY_COST = 85.2 + 30.1 + 206.9 + 7.5

# Neutron wall loads p_wn in MW/m^2: of Appendix A (p. 14), and of Table VIII.
WALL_LOADS = (0.76, 0.78)


class CoilGeometry(NamedTuple):
    """Geometry and volumes of the coils at one coil thickness.

    Attributes
    ----------
    half_width : float
        Horizontal semi-axis a_c to the centre of the winding pack (Eq. 25), in m.
    half_height : float
        Vertical semi-axis b_c to the centre of the winding pack (Eq. 26), in m.
    mean_radius : float
        The rms semi-axis abar_c of Eq. (27), in m.
    length : float
        Length l_c = 2 pi abar_c of one coil (Eq. 27), in m.
    coil_volume : float
        Volume V_mc of the coils with their local structure (A.5), in m^3.
    structure_volume : float
        Volume V_st of the structure that supports the coils (A.9), in m^3.
    fusion_island_volume : float
        Volume V_FI of the cylinder that encloses the coils (A.13), in m^3.
    """

    half_width: float
    half_height: float
    mean_radius: float
    length: float
    coil_volume: float
    structure_volume: float
    fusion_island_volume: float


def percent_difference(model: float, printed: float) -> float:
    """Return the difference of a computed value from a printed one, in %.

    Parameters
    ----------
    model : float
        The computed value, in any unit.
    printed : float
        The value the source prints, in the unit of ``model``.

    Returns
    -------
    float
        ``100 (model - printed) / printed``, in %.
    """
    return 100.0 * (model - printed) / printed


def coil_geometry(coil_thickness: float) -> CoilGeometry:
    """Return the coil geometry of Eqs. (25) to (27) and the volumes of (A.5), (A.9), (A.13).

    Parameters
    ----------
    coil_thickness : float
        Thickness ct of the coils, in m.

    Returns
    -------
    CoilGeometry
        The semi-axes, mean radius and length of the coils, in m, and their volumes, in m^3.
    """
    half_width = 0.5 * (
        INNER_SHIELD_GAPS + 2 * WALL_HALF_WIDTH + OUTER_SHIELD_GAPS + coil_thickness
    )
    half_height = 0.5 * (2 * WALL_HALF_HEIGHT + 2 * OUTER_SHIELD_GAPS + coil_thickness)
    mean_radius = half_width * sqrt((1 + (half_height / half_width) ** 2) / 2)
    length = 2 * pi * mean_radius
    coil_volume = 1.6 * COIL_AREA * (1 + STRUCTURE_RATIO) * length
    shell = (
        2
        * pi**2
        * COIL_MAJOR_RADIUS
        * (
            (half_width + coil_thickness) * (half_height + coil_thickness)
            - (half_width - coil_thickness) * (half_height - coil_thickness)
        )
    )
    structure_volume = shell - (1 + STRUCTURE_RATIO) * COIL_AREA * length
    fusion_island_volume = (
        pi
        * (COIL_MAJOR_RADIUS + half_width + 0.5 * coil_thickness) ** 2
        * 2
        * (half_height + 0.5 * coil_thickness)
    )
    return CoilGeometry(
        half_width,
        half_height,
        mean_radius,
        length,
        coil_volume,
        structure_volume,
        fusion_island_volume,
    )


def solve_coil_thickness(volume_name: str, target: float) -> float:
    """Return the coil thickness at which a volume of the coil geometry takes a value.

    It bisects 200 times between 0.01 m and 3.0 m.

    Parameters
    ----------
    volume_name : str
        Name of the volume in ``CoilGeometry``.
    target : float
        The value of the volume, in m^3.

    Returns
    -------
    float
        The coil thickness ct, in m.
    """
    lower, upper = 0.01, 3.0
    for _ in range(200):
        middle = 0.5 * (lower + upper)
        if getattr(coil_geometry(middle), volume_name) < target:
            lower = middle
        else:
            upper = middle
    return 0.5 * (lower + upper)


def field_ratio(coil_count: int) -> float:
    """Return the ratio B/B_m of the plasma field to the maximum coil field of Eq. (29).

    Parameters
    ----------
    coil_count : int
        Number of coils N_c.

    Returns
    -------
    float
        The ratio B/B_m, dimensionless.
    """
    coil_radius = sqrt(COIL_AREA / (pi * coil_count))
    return (
        coil_radius
        / MAJOR_RADIUS
        / (1 / coil_count + 0.5 * (coil_count - 1) * coil_radius / (coil_count * INNER_COIL_RADIUS))
    )


def blanket_volume() -> float:
    """Return the blanket volume V_b of (A.7), in m^3."""
    blanket_ellipticity = (WALL_HALF_HEIGHT + BLANKET_THICKNESS) / (
        WALL_HALF_WIDTH + BLANKET_THICKNESS
    )
    return (
        2
        * pi**2
        * (
            (WALL_HALF_WIDTH + BLANKET_THICKNESS) ** 2 * blanket_ellipticity * MAJOR_RADIUS
            - WALL_HALF_WIDTH**2 * ELLIPTICITY * MAJOR_RADIUS
        )
    )


def print_plasma_and_wall() -> None:
    """Print a_w and b_w, the plasma volume of Eq. (2) and the wall area of Eq. (4)."""
    sys.stdout.write(f"aw, bw {WALL_HALF_WIDTH} {WALL_HALF_HEIGHT}\n")
    plasma_volume = 2 * pi**2 * MAJOR_RADIUS * MINOR_RADIUS**2 * ELLIPTICITY
    sys.stdout.write(f"Vp Eq.(2) {plasma_volume} printed 9423\n")
    wall_area = (
        2
        * pi**2
        * MAJOR_RADIUS
        * MINOR_RADIUS
        * WALL_TO_MINOR_RADIUS
        * sqrt(2 + 2 * ELLIPTICITY**2)
    )
    sys.stdout.write(f"Aw Eq.(4) {wall_area} printed 4877\n")


def print_blanket_and_shield() -> None:
    """Print the blanket volume of (A.7) and the shield volume of (A.6) and (A.8)."""
    blanket = blanket_volume()
    sys.stdout.write(
        f"Vb (A.7) {blanket:.1f} printed 2343 diff "
        f"{percent_difference(blanket, TABLE_IX_BLANKET_VOLUME):+.2f}%\n"
    )
    shield_ellipticity = (WALL_HALF_HEIGHT + OUTER_SHIELD_GAPS) / (
        WALL_HALF_WIDTH + 0.5 * (OUTER_SHIELD_GAPS + INNER_SHIELD_GAPS)
    )
    # a_c - 0.5 ct, from Eq. (25).
    inner_coil_half_width = WALL_HALF_WIDTH + 0.5 * (INNER_SHIELD_GAPS + OUTER_SHIELD_GAPS)
    blanket_shield_gaps = (
        2 * pi**2 * inner_coil_half_width**2 * shield_ellipticity * COIL_MAJOR_RADIUS
        - 2 * pi**2 * WALL_HALF_WIDTH**2 * ELLIPTICITY * MAJOR_RADIUS
    )
    shield = blanket_shield_gaps - blanket
    sys.stdout.write(
        f"Rc {COIL_MAJOR_RADIUS}, k2 {shield_ellipticity:.4f}, "
        f"Vbsg {blanket_shield_gaps:.1f}, Vsg (A.8) {shield:.1f} printed 6120 diff "
        f"{percent_difference(shield, TABLE_IX_SHIELD_VOLUME):+.2f}%\n"
    )


def print_coil_constants() -> None:
    """Print J_c of (A.1), A_c of (A.2) and (B_m/12)^1.5 of (A.4)."""
    sys.stdout.write(
        f"Jc {COIL_CURRENT_DENSITY:.3f} MA/m2, Ac {COIL_AREA:.3f} m2, "
        f"(Bm/12)^1.5 {STRUCTURE_RATIO:.4f}\n"
    )


def print_thickness_for_each_volume() -> None:
    """Print the coil thickness, and number of coils, that gives each Table IX volume."""
    for name, volume_name, target in (
        ("Vmc", "coil_volume", TABLE_IX_COIL_VOLUME),
        ("Vst", "structure_volume", TABLE_IX_STRUCTURE_VOLUME),
        ("VFI", "fusion_island_volume", TABLE_IX_FUSION_ISLAND_VOLUME),
    ):
        coil_thickness = solve_coil_thickness(volume_name, target)
        sys.stdout.write(
            f"ct that gives {name}={target}: {coil_thickness:.4f} m -> Nc = 0.5 Ac/ct^2 = "
            f"{0.5 * COIL_AREA / coil_thickness**2:.2f}\n"
        )


def print_field_ratio() -> None:
    """Print B/B_m of Eq. (29) and the coil thickness for each number of coils."""
    for coil_count in EQ_29_COIL_COUNTS:
        sys.stdout.write(
            f"Eq.(29) Nc={coil_count}: B/Bm={field_ratio(coil_count):.3f}, "
            f"ct={sqrt(0.5 * COIL_AREA / coil_count):.3f}\n"
        )


def print_geometry_at_thicknesses() -> None:
    """Print the coil geometry at the thickness that gives V_FI, and at 18, 21 and 24 coils."""
    fusion_island_thickness = solve_coil_thickness(
        "fusion_island_volume", TABLE_IX_FUSION_ISLAND_VOLUME
    )
    coil_thicknesses = (
        fusion_island_thickness,
        *(sqrt(0.5 * COIL_AREA / coil_count) for coil_count in GEOMETRY_COIL_COUNTS),
    )
    for coil_thickness in coil_thicknesses:
        geometry = coil_geometry(coil_thickness)
        coil_difference = percent_difference(geometry.coil_volume, TABLE_IX_COIL_VOLUME)
        structure_difference = percent_difference(
            geometry.structure_volume, TABLE_IX_STRUCTURE_VOLUME
        )
        fusion_island_difference = percent_difference(
            geometry.fusion_island_volume, TABLE_IX_FUSION_ISLAND_VOLUME
        )
        sys.stdout.write(
            f"ct={coil_thickness:.4f}: ac={geometry.half_width:.3f} "
            f"bc={geometry.half_height:.3f} abar={geometry.mean_radius:.3f} "
            f"lc={geometry.length:.2f} Vmc={geometry.coil_volume:.0f} "
            f"({coil_difference:+.2f}%) "
            f"Vst={geometry.structure_volume:.0f} ({structure_difference:+.2f}%) "
            f"VFI={geometry.fusion_island_volume:.0f} ({fusion_island_difference:+.2f}%)\n"
        )
        # The structure if the 1.6 of (A.5) were in the subtraction of (A.9).
        shell = geometry.structure_volume + (1 + STRUCTURE_RATIO) * COIL_AREA * geometry.length
        sys.stdout.write(f"     Vst with 1.6 in subtraction: {shell - geometry.coil_volume:.0f}\n")


def print_aries_cs() -> None:
    """Print Eqs. (25) to (27) for the ARIES-CS coil of Sec. III.B.1."""
    half_width = 0.5 * (
        ARIES_CS_INNER_SHIELD_GAPS
        + 2 * ARIES_CS_WALL_HALF_WIDTH
        + ARIES_CS_OUTER_SHIELD_GAPS
        + ARIES_CS_COIL_THICKNESS
    )
    half_height = 0.5 * (
        2 * ARIES_CS_WALL_HALF_HEIGHT + 2 * ARIES_CS_OUTER_SHIELD_GAPS + ARIES_CS_COIL_THICKNESS
    )
    sys.stdout.write(
        f"ARIES-CS ac={half_width:.3f} (printed 2.33) bc={half_height:.3f} (5.09) "
        f"abar={sqrt((half_width**2 + half_height**2) / 2):.3f} (3.96)\n"
    )
    sys.stdout.write(
        f"  abar with printed ac,bc: {sqrt((2.33**2 + 5.09**2) / 2):.3f}; "
        f"lc=2pi*3.96={2 * pi * 3.96:.2f} (24.9); 38.8/24.9={38.8 / 24.9:.3f} (1.56)\n"
    )


def print_fusion_island_cost() -> None:
    """Print the Table IX costs from Table X, and C_FI of (A.10) and of Sec. IV.A.1."""
    sys.stdout.write(
        f"Cmc {COIL_COST:.1f} (9527) Cst {STRUCTURE_COST:.1f} (2144) "
        f"Csg {SHIELD_COST:.1f} (1775) Cbl {BLANKET_COST:.2f} (1756) "
        f"Caux {HEATING_COST:.1f} (1855)\n"
    )
    heat_transfer = 221 * (TOTAL_POWER / 4150) ** 0.6
    sys.stdout.write(f"heat transfer 221(Pt/4150)^0.6 = {heat_transfer:.2f}\n")
    fusion_island = (
        heat_transfer
        + COIL_COST
        + 1.25 * SHIELD_COST
        + STRUCTURE_COST
        + 1.1 * BLANKET_COST
        + 1.1 * HEATING_COST
    )
    fusion_island_from_table = heat_transfer + 9527 + 1.25 * 1775 + 2144 + 1.1 * 1756 + 1.1 * 1855
    fusion_island_section_iva1 = (
        heat_transfer
        + 1.5 * COIL_COST
        + 1.5 * SHIELD_COST
        + STRUCTURE_COST
        + 1.1 * BLANKET_COST
        + 1.1 * HEATING_COST
    )
    sys.stdout.write(
        f"CFI (A.10) {fusion_island:.1f} / with Table IX costs {fusion_island_from_table:.1f}  "
        f"printed 18306 diff {percent_difference(fusion_island, 18306):+.3f}%\n"
    )
    sys.stdout.write(
        f"CFI as printed in Sec. IV.A.1 (1.5 Cmc, 1.5 Csg) {fusion_island_section_iva1:.1f} "
        f"diff {percent_difference(fusion_island_section_iva1, 18306):+.1f}%\n"
    )


def print_direct_cost() -> None:
    """Print the balance of plant and buildings of (A.11), and C_D."""
    balance_of_plant = (900 + 900 * NET_ELECTRIC_POWER / 1200) * (TOTAL_POWER / 4150) ** 0.6
    balance_of_plant_section_iva3 = (
        900 * (NET_ELECTRIC_POWER / 1000 / 1.2) * (TOTAL_POWER / 4150) ** 0.6
    )
    buildings = 839 * (TABLE_IX_FUSION_ISLAND_VOLUME / 5100) ** 0.67
    direct = 1.15 * (balance_of_plant + buildings + 18306)
    sys.stdout.write(
        f"BOP (A.11) {balance_of_plant:.1f} (10726)  "
        f"literal Sec.IV.A.3 900(Pe[GW]/1.2) {balance_of_plant_section_iva3:.1f}\n"
    )
    sys.stdout.write(
        f"buildings {buildings:.1f} (3598, and Table IX 'CFI' column 3598)  "
        f"CD {direct:.1f} (37525) diff {percent_difference(direct, PRINTED_DIRECT_COST):+.3f}%\n"
    )


def print_yearly_charges() -> None:
    """Print f_IND, the factor of (A.15), C_ba, C_aa, C_OM, C_lpp and the sum C_F."""
    sys.stdout.write(f"fIND {INDIRECT_FACTOR} (1.375) m {REPLACEMENT_FACTOR:.5f} (1.1153)\n")
    for wall_load in WALL_LOADS:
        blanket_lifetime = 15 / (AVAILABILITY * wall_load)
        sys.stdout.write(
            f"  pwn={wall_load}: Tbl={blanket_lifetime:.2f} yr, Cba with Cbl=1756: "
            f"{REPLACEMENT_FACTOR * 1756 / blanket_lifetime:.2f}, with 0.75*2343: "
            f"{REPLACEMENT_FACTOR * BLANKET_COST / blanket_lifetime:.2f} (85.2)\n"
        )
    sys.stdout.write(f"  Cba with Tbl=23 yr, Cbl=1756: {REPLACEMENT_FACTOR * 1756 / 23:.2f}\n")
    heating_replacement = 0.1 * HEATING_COST * REPLACEMENT_FACTOR
    sys.stdout.write(
        f"Caa = 0.1*Caux*m {heating_replacement:.2f} (206.9); 0.1*Caux {0.1 * HEATING_COST:.1f}; "
        f"0.1*1.1*Caux*m {0.1 * 1.1 * HEATING_COST * REPLACEMENT_FACTOR:.1f}\n"
    )
    sys.stdout.write(
        f"COM (A.18) {OPERATION_COST:.2f} (240.4)  "
        f"Clpp (A.19) {LARGE_PLANT_COST:.2f} (printed 329.7)\n"
    )
    sys.stdout.write(f"CF sum {PRINTED_YEARLY_COST:.1f} (329.7)\n")


def print_cost_of_electricity() -> None:
    """Print the COE of (A.20) for three values of C_lpp, and as printed in Sec. IV.A.4."""
    for label, large_plant in (
        ("Clpp=(A.19)", LARGE_PLANT_COST),
        ("Clpp=329.7 as printed", 329.7),
        ("no Clpp", 0.0),
    ):
        cost_of_electricity = (
            1e6
            * (
                CAPITAL_COST * FIXED_CHARGE_RATE
                + PRINTED_YEARLY_COST
                + OPERATION_COST
                + large_plant
            )
            / (NET_ELECTRIC_POWER * 8760 * AVAILABILITY)
            + 0.5
        )
        sys.stdout.write(
            f"COE (A.20) {label}: {cost_of_electricity:.2f} mill/kWh (117.7) "
            f"diff {percent_difference(cost_of_electricity, 117.7):+.2f}%\n"
        )
    cost_of_electricity_section_iva4 = (
        1e3
        * (
            CAPITAL_COST * FIXED_CHARGE_RATE
            + PRINTED_YEARLY_COST
            + OPERATION_COST
            + LARGE_PLANT_COST
        )
        / (NET_ELECTRIC_POWER * 1e3 * 8760 * AVAILABILITY)
        + 0.5
    )
    sys.stdout.write(
        f"COE as printed in IV.A.4 (10^3, Pe in kW): {cost_of_electricity_section_iva4:.4f}\n"
    )


def print_bforge_scope() -> None:
    """Print the operating cost and COE without C_ta and C_lpp, with C_ba at 0.76 MW/m^2."""
    blanket_replacement = (
        REPLACEMENT_FACTOR
        * BLANKET_UNIT_COST
        * TABLE_IX_BLANKET_VOLUME
        / (15 / (AVAILABILITY * 0.76))
    )
    operating = blanket_replacement + 0.1 * HEATING_COST * REPLACEMENT_FACTOR + 7.5 + OPERATION_COST
    cost_of_electricity = (
        1e6
        * (CAPITAL_COST * FIXED_CHARGE_RATE + operating)
        / (NET_ELECTRIC_POWER * 8760 * AVAILABILITY)
        + 0.5
    )
    sys.stdout.write(
        f"BForge scope: operating {operating:.1f} $M/yr, COE {cost_of_electricity:.2f} "
        f"mill/kWh (source 117.7, diff {percent_difference(cost_of_electricity, 117.7):+.2f}%)\n"
    )
    sys.stdout.write(
        f"capital charge per yr {CAPITAL_COST * FIXED_CHARGE_RATE:.1f}, CCO {CAPITAL_COST:.1f}\n"
    )


def print_restated_numbers() -> None:
    """Print the blanket lifetimes, wall load, total power, fuel cost and Vogtle ratios."""
    sys.stdout.write(
        f"Sec II.B.7 lifetime 15/(0.85*0.78) = {15 / (0.85 * 0.78):.2f}; "
        f"App A 15/(0.85*0.76) = {15 / (0.85 * 0.76):.2f}\n"
    )
    sys.stdout.write(f"(P14+P2.45)/Aw = {(3167 + 621) / 4877:.4f}\n")
    sys.stdout.write(
        f"Pt = Pc+1.4P14+2.45P2.45+Paux = {6885 + 1.4 * 3167 + 2.45 * 621 + 350:.1f}; "
        f"with g2.45=2.5: {6885 + 1.4 * 3167 + 2.5 * 621 + 350:.1f}\n"
    )
    sys.stdout.write(
        f"ARIES-CS-type Cfa original: 24*0.1+0.4 = {24 * 0.1 + 0.4:.1f} -> 7.5 implies "
        f"factor {7.5 / (24 * 0.1 + 0.4):.2f}\n"
    )
    sys.stdout.write(f"Vogtle 14.0/2.234 = {14.0 / 2.234:.2f}; 37.5/5.95 = {37.5 / 5.95:.2f}\n")


def main() -> None:
    """Print each equation of the source on its reference reactor beside its printed value."""
    print_plasma_and_wall()
    print_blanket_and_shield()
    print_coil_constants()
    print_thickness_for_each_volume()
    print_field_ratio()
    print_geometry_at_thicknesses()
    print_aries_cs()
    print_fusion_island_cost()
    print_direct_cost()
    print_yearly_charges()
    print_cost_of_electricity()
    print_bforge_scope()
    print_restated_numbers()


if __name__ == "__main__":
    main()
