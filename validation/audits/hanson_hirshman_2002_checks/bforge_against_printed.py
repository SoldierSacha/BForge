"""Compare BForge with Eqs. (7) and (8) of Hanson and Hirshman (2002) at 60 digits.

The source is J. D. Hanson and S. P. Hirshman, Phys. Plasmas 9, 4410 (2002),
DOI 10.1063/1.1507589, and the sheet is ``validation/audits/hanson_hirshman_2002.md``
(section "Checked against the source itself"). ``bforge.filament_magnetic_field`` and
``bforge.filament_vector_potential`` are compared with Eqs. (7) and (8) evaluated at 60
digits, by ``printed_equations.py`` in this folder, for the same IEEE double inputs. Run it
from the repository root::

    uv run python validation/audits/hanson_hirshman_2002_checks/bforge_against_printed.py

It prints sections 1 to 9: generic points, the sign and direction, the points of Fig. 2, the
extensions of a segment, points on it, points beside it, points far from it, the docstring
examples and points far from a closed square loop. The current is 1 A throughout.
"""

import math
import sys
from collections.abc import Sequence
from decimal import Decimal

import numpy as np
from printed_equations import MU_0 as PRINTED_MU_0
from printed_equations import eq7, eq8, to_decimal

import bforge
from bforge.constants import MU_0

MACHINE_EPSILON = float(np.finfo(float).eps)
# mu_0 I / (4 pi) with I = 1 A, in T m.
PREFACTOR = MU_0 / (4 * math.pi)
# A generic segment, in m.
GENERIC_START = [0.3, -0.2, 0.5]
GENERIC_END = [1.1, 0.4, -0.25]
# A square loop of side 2 m in the plane z = 0, closed on its first vertex, in m.
SQUARE = [[1, 1, 0], [-1, 1, 0], [-1, -1, 0], [1, -1, 0], [1, 1, 0]]

Vector = Sequence[float]


def reference_field(point: Vector, start: Vector, end: Vector) -> list[float]:
    """Return Eq. (8) at 60 digits for the double inputs, rounded to double, in T."""
    return [float(p) for p in eq8(to_decimal(point), to_decimal(start), to_decimal(end))]


def reference_potential(point: Vector, start: Vector, end: Vector) -> list[float]:
    """Return Eq. (7) at 60 digits for the double inputs, rounded to double, in T m."""
    return [float(p) for p in eq7(to_decimal(point), to_decimal(start), to_decimal(end))]


def relative_error(computed: Vector, reference: Vector) -> float:
    """Return the vector relative error |computed - reference| / |reference| in double."""
    computed_array, reference_array = np.asarray(computed, float), np.asarray(reference, float)
    return float(np.linalg.norm(computed_array - reference_array) / np.linalg.norm(reference_array))


def bforge_field(point: Vector, start: Vector, end: Vector) -> np.ndarray:
    """Return the field of BForge at one point from one segment, in T."""
    return np.asarray(bforge.filament_magnetic_field([point], [start, end], 1.0))[0]


def bforge_potential(point: Vector, start: Vector, end: Vector) -> np.ndarray:
    """Return the vector potential of BForge at one point from one segment, in T m."""
    return np.asarray(bforge.filament_vector_potential([point], [start, end], 1.0))[0]


def print_generic_points() -> None:
    """Print section 1: BForge against Eqs. (7) and (8) at generic points."""
    sys.stdout.write("== 1. Generic points, one segment (current 1 A) ==\n")
    start, end = GENERIC_START, GENERIC_END
    for point in [[0.7, 1.3, -0.4], [-2.0, 0.5, 3.0], [1.0, 0.2, 0.0], [15.0, -7.0, 4.0]]:
        field_error = relative_error(
            bforge_field(point, start, end), reference_field(point, start, end)
        )
        potential_error = relative_error(
            bforge_potential(point, start, end), reference_potential(point, start, end)
        )
        sys.stdout.write(
            f"x={point}: B rel err {field_error:.1e}, A rel err {potential_error:.1e}; "
            f"B ref {reference_field(point, start, end)}, "
            f"bforge {bforge_field(point, start, end).tolist()}\n"
        )


def print_sign_and_direction() -> None:
    """Print section 2: the sign and direction of B and A beside a segment along +z."""
    sys.stdout.write("\n== 2. Sign and direction: segment along +z, point on +x ==\n")
    field = bforge_field([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0])
    potential = bforge_potential([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 0.0, 1.0])
    sys.stdout.write(
        f"B = {field.tolist()} (e x R_i = z x x = +y); A = {potential.tolist()} (along +e = +z)\n"
    )
    sys.stdout.write(
        f"B_y / (mu0 I/4pi) = {field[1] / PREFACTOR:.15f}; "
        "Eq. (8) gives 2L(Ri+Rf)/(RiRf((Ri+Rf)^2-L^2)) "
        f"= {2 * 2 * (2 * math.sqrt(2)) / (2 * (8 - 4)):.15f}\n"
    )
    sys.stdout.write(
        f"A_z / (mu0 I/4pi) = {potential[2] / PREFACTOR:.15f}; "
        "Eq. (7) gives ln((2 sqrt2 + 2)/(2 sqrt2 - 2)) "
        f"= {math.log((2 * math.sqrt(2) + 2) / (2 * math.sqrt(2) - 2)):.15f}\n"
    )


def print_fig2_points() -> None:
    """Print section 3: BForge against Eq. (7) at the points of Fig. 2 and closer to the axis."""
    sys.stdout.write(
        "\n== 3. Fig. 2 points x = (sqrt5, y, 0), y = 1e-7 .. 1e-2, segment (0,0,0)-(1,0,0) ==\n"
    )
    heights = 10.0 ** np.linspace(-7, -2, 501)
    points = np.column_stack(
        [np.full_like(heights, math.sqrt(5.0)), heights, np.zeros_like(heights)]
    )
    potentials = np.asarray(bforge.filament_vector_potential(points, [[0, 0, 0], [1, 0, 0]], 1.0))
    errors = [
        relative_error(
            potentials[k], reference_potential(points[k].tolist(), [0.0, 0, 0], [1.0, 0, 0])
        )
        for k in range(len(heights))
    ]
    sys.stdout.write(f"bforge A, max relative error over 501 points: {max(errors):.1e}\n")
    for height in [1e-8, 1e-12, 0.0]:
        point = [math.sqrt(5.0), height, 0.0]
        computed = bforge_potential(point, [0.0, 0, 0], [1.0, 0, 0])[0] / PREFACTOR
        reference = reference_potential(point, [0.0, 0, 0], [1.0, 0, 0])[0] / PREFACTOR
        sys.stdout.write(
            f"y={height:.0e}: bforge A_x/(mu0I/4pi) = {computed:.15f}, "
            f"Eq. (7) at 60 digits: {reference:.15f}\n"
        )


def print_extensions() -> None:
    """Print section 4: BForge on both extensions of a segment against ln(1 + L/alpha)."""
    sys.stdout.write("\n== 4. Extensions of a segment (0,0,0)-(0,0,1) ==\n")
    for point in [[0.0, 0.0, 3.0], [0.0, 0.0, -2.0], [0.0, 0.0, 1.0 + 1e-9]]:
        potential = bforge_potential(point, [0.0, 0, 0], [0.0, 0, 1])
        field = bforge_field(point, [0.0, 0, 0], [0.0, 0, 1])
        # The distance alpha of the double input from the nearer end, exactly.
        alpha_exact = (
            abs(Decimal(point[2]) - Decimal(1)) if point[2] > 0 else abs(Decimal(point[2]))
        )
        exact = float((1 + 1 / alpha_exact).ln())
        sys.stdout.write(
            f"x={point!r}: A_z/(mu0I/4pi) = {potential[2] / PREFACTOR:.15f} vs "
            f"ln(1 + L/alpha) = {exact:.15f} "
            f"(alpha of the double input = {float(alpha_exact):.10e}); B = {field.tolist()}\n"
        )


def print_on_segment() -> None:
    """Print section 5: BForge on a segment and at its vertices."""
    sys.stdout.write("\n== 5. On the segment and at a vertex ==\n")
    for point in [[0.0, 0.0, 0.25], [0.0, 0.0, 0.0], [0.0, 0.0, 1.0]]:
        field = bforge_field(point, [0.0, 0, 0], [0.0, 0, 1])
        potential = bforge_potential(point, [0.0, 0, 0], [0.0, 0, 1])
        sys.stdout.write(f"x={point}: B = {field.tolist()}, A = {potential.tolist()}\n")


def beside_message(point: Vector, start: Vector, end: Vector, distance: float) -> str:
    """Return the errors of BForge at a point ``distance`` m beside a 2 m segment.

    Where BForge gives nan, it returns the magnitudes of Eqs. (8) and (7) instead.
    """
    field, potential = bforge_field(point, start, end), bforge_potential(point, start, end)
    exact_field = reference_field(point, start, end)
    exact_potential = reference_potential(point, start, end)
    if np.all(np.isfinite(field)):
        return (
            f"B rel err {relative_error(field, exact_field):.1e} "
            f"(eps L/s = {MACHINE_EPSILON * 2 / distance:.1e}), "
            f"A rel err {relative_error(potential, exact_potential):.1e}"
        )
    return (
        f"bforge gives nan; exact Eq. (8) |B| = {np.linalg.norm(exact_field):.3e} T, "
        f"Eq. (7) |A| = {np.linalg.norm(exact_potential):.3e} T m"
    )


def print_beside_segment() -> None:
    """Print section 6: BForge beside a slanted 2 m segment against Eqs. (8) and (7)."""
    sys.stdout.write(
        "\n== 6. Beside a slanted 2 m segment (coordinates of order 1): "
        "bforge vs exact Eq. (8)/(7) ==\n"
    )
    axis = np.array([0.6, 0.48, 0.64])
    normal = np.array([0.8, -0.36, -0.48])
    start, end = (-axis).tolist(), axis.tolist()
    for where, centre in [
        ("middle", np.zeros(3)),
        ("near the start, 1 cm in", -axis + 0.01 * axis),
    ]:
        for distance in [1e-2, 1e-5, 1e-8, 1e-11, 1e-13, 3e-14, 1e-14, 3e-15, 1e-15, 3e-16]:
            point = (centre + distance * normal).tolist()
            message = beside_message(point, start, end, distance)
            sys.stdout.write(f"{where}, s={distance:.0e}: {message}\n")


def print_far_from_segment() -> None:
    """Print section 7: BForge far from one oblique segment against Eqs. (8) and (7)."""
    sys.stdout.write("\n== 7. Far from one segment (oblique, length about 1.24 m) ==\n")
    start, end = GENERIC_START, GENERIC_END
    for distance in [1e4, 1e8, 1e12, 1e17, 1e25]:
        point = [0.6 * distance, 0.48 * distance, 0.64 * distance + 0.3]
        field_error = relative_error(
            bforge_field(point, start, end), reference_field(point, start, end)
        )
        potential_error = relative_error(
            bforge_potential(point, start, end), reference_potential(point, start, end)
        )
        sys.stdout.write(
            f"r={distance:.0e}: B rel err {field_error:.1e}, A rel err {potential_error:.1e}\n"
        )


def square_field_exact(point: Vector) -> list[Decimal]:
    """Return Eq. (8) summed over the four sides of ``SQUARE`` at 60 digits, in T."""
    exact = [Decimal(0), Decimal(0), Decimal(0)]
    for k in range(4):
        side_field = eq8(
            to_decimal(point),
            to_decimal([float(c) for c in SQUARE[k]]),
            to_decimal([float(c) for c in SQUARE[k + 1]]),
        )
        exact = [p + q for p, q in zip(exact, side_field, strict=True)]
    return exact


def print_docstring_examples() -> None:
    """Print section 8: the examples of the BForge docstrings against Eqs. (8) and (7)."""
    sys.stdout.write("\n== 8. Docstring examples ==\n")
    centre_field = float(np.asarray(bforge.filament_magnetic_field([[0, 0, 0]], SQUARE, 1.0))[0, 2])
    summed = sum(
        eq8(
            to_decimal([0.0, 0, 0]),
            to_decimal([float(c) for c in SQUARE[k]]),
            to_decimal([float(c) for c in SQUARE[k + 1]]),
        )[2]
        for k in range(4)
    )
    sys.stdout.write(
        f"square loop centre: bforge {centre_field:.16e}, Eq. (8) summed {float(summed):.16e}, "
        f"sqrt2 mu0 I/pi {math.sqrt(2) * MU_0 / math.pi:.16e}\n"
    )
    wire_potential = float(
        np.asarray(bforge.filament_vector_potential([[1, 0, 0]], [[0, 0, -1], [0, 0, 1]], 1.0))[
            0, 2
        ]
    )
    sys.stdout.write(
        f"wire example: bforge {wire_potential:.16e}, "
        f"Eq. (7) {reference_potential([1.0, 0, 0], [0.0, 0, -1], [0.0, 0, 1])[2]:.16e}\n"
    )


def print_far_from_square() -> None:
    """Print section 9: BForge far from a closed square loop against Eq. (8) summed."""
    sys.stdout.write(
        "\n== 9. Far from a closed square loop of side 2 m: "
        "bforge vs Eq. (8) summed at 60 digits ==\n"
    )
    for distance in [1e2, 1e4, 1e6, 1e8]:
        point = [0.36 * distance, -0.48 * distance, 0.8 * distance]
        computed = np.asarray(bforge.filament_magnetic_field([point], SQUARE, 1.0))[0]
        exact = [float(p) for p in square_field_exact(point)]
        sys.stdout.write(
            f"r={distance:.0e}: B rel err {relative_error(computed, exact):.1e} "
            f"(eps r/a with a = 2 m: {MACHINE_EPSILON * distance / 2:.1e})\n"
        )


def main() -> None:
    """Print sections 1 to 9 of the comparison of BForge with Eqs. (7) and (8)."""
    if float(PRINTED_MU_0) != float(MU_0):
        message = f"MU_0 of printed_equations.py, {PRINTED_MU_0}, is not that of BForge, {MU_0}"
        raise ValueError(message)
    print_generic_points()
    print_sign_and_direction()
    print_fig2_points()
    print_extensions()
    print_on_segment()
    print_beside_segment()
    print_far_from_segment()
    print_docstring_examples()
    print_far_from_square()


if __name__ == "__main__":
    main()
