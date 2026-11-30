"""Evaluate the equations of Hanson and Hirshman (2002) as printed, for their source sheet.

The source is J. D. Hanson and S. P. Hirshman, Phys. Plasmas 9, 4410 (2002),
DOI 10.1063/1.1507589, and the sheet is ``validation/audits/hanson_hirshman_2002.md``
(section "Checked against the source itself"). It uses the standard library only and takes
nothing from ``bforge``. Run it from the repository root::

    python3 -I validation/audits/hanson_hirshman_2002_checks/printed_equations.py

The numbers of the sheet were printed by Python 3.11. Python 3.12 and later add floats in
``sum`` with compensated summation, which brings the Simpson value of Eq. (2) to within
3e-16 of Eq. (7) instead of 1e-15 to 5e-15; every other line is the same.

High-precision values use ``decimal`` at 60 digits; IEEE double values use ``math``. It
prints A, the consistency of the printed equations among themselves; B, their limits; C, the
relative error of Eq. (4) in double at the points of Fig. 2; and D, where the printed forms
lose digits in double. ``bforge_against_printed.py`` and ``bforge_vs_printed_in_double.py``
import its functions.

Notation of the paper (p. 4410): segment from x_i to x_f, L = |x_f - x_i|,
e = (x_f - x_i) / L, R_i(f) = x - x_i(f), R_i(f) = |R_i(f)|, R_i(f)par = e . R_i(f).
In the code, ``point`` is x, ``start`` and ``end`` are x_i and x_f, ``length`` is L and
``direction`` is e; the current I is 1 A.
"""

import math
import statistics
import sys
from collections.abc import Callable, Sequence
from decimal import Decimal, getcontext
from typing import NamedTuple

getcontext().prec = 60
# CODATA 2022 value in H/m, the one BForge uses; the paper prints only the symbol.
MU_0 = 1.25663706127e-6
PI_DECIMAL = Decimal("3.14159265358979323846264338327950288419716939937510582097494")
# mu_0 I / (4 pi) with I = 1 A, in T m.
PREFACTOR = Decimal(MU_0) / (4 * PI_DECIMAL)

Scalar = Decimal | float
Vector = Sequence[Scalar]
Equation = Callable[[Vector, Vector, Vector], list[Scalar]]

# A segment and four field points at which the printed equations are compared, in m.
GENERIC_START = [Decimal("0.3"), Decimal("-0.2"), Decimal("0.5")]
GENERIC_END = [Decimal("1.1"), Decimal("0.4"), Decimal("-0.25")]
GENERIC_POINTS = [
    [Decimal("0.7"), Decimal("1.3"), Decimal("-0.4")],
    [Decimal("-2.0"), Decimal("0.5"), Decimal("3.0")],
    [Decimal("1.0"), Decimal("0.2"), Decimal("0.0")],
    [Decimal("15.0"), Decimal("-7.0"), Decimal("4.0")],
]
# A segment of length 2 m along z, centred on the origin, in m.
TWO_METRE_START = [0.0, 0.0, -1.0]
TWO_METRE_END = [0.0, 0.0, 1.0]
# The segment of Fig. 2, in m, and the number of intervals of its log-spaced y.
FIG2_START = [0.0, 0.0, 0.0]
FIG2_END = [1.0, 0.0, 0.0]
FIG2_INTERVALS = 500


class Geometry(NamedTuple):
    """Quantities of p. 4410 for one segment and one field point, in m."""

    r_i_vec: list[Scalar]
    r_f_vec: list[Scalar]
    length: Scalar
    direction: list[Scalar]
    r_i: Scalar
    r_f: Scalar
    r_i_par: Scalar
    r_f_par: Scalar


def sub(first: Vector, second: Vector) -> list[Scalar]:
    """Return the difference of two vectors, component by component."""
    return [p - q for p, q in zip(first, second, strict=True)]


def dot(first: Vector, second: Vector) -> Scalar:
    """Return the dot product of two vectors."""
    return sum(p * q for p, q in zip(first, second, strict=True))


def cross(first: Vector, second: Vector) -> list[Scalar]:
    """Return the cross product of two vectors."""
    return [
        first[1] * second[2] - first[2] * second[1],
        first[2] * second[0] - first[0] * second[2],
        first[0] * second[1] - first[1] * second[0],
    ]


def norm(vector: Vector) -> Scalar:
    """Return the Euclidean length of a vector, in the arithmetic of its components."""
    if isinstance(vector[0], Decimal):
        return dot(vector, vector).sqrt()
    return math.sqrt(dot(vector, vector))


def scale(factor: Scalar, vector: Vector) -> list[Scalar]:
    """Return a vector multiplied by a scalar."""
    return [factor * p for p in vector]


def geometry(point: Vector, start: Vector, end: Vector) -> Geometry:
    """Return the quantities defined on p. 4410, in the arithmetic of the inputs."""
    r_i_vec, r_f_vec = sub(point, start), sub(point, end)
    segment = sub(end, start)
    length = norm(segment)
    direction = [p / length for p in segment]
    r_i, r_f = norm(r_i_vec), norm(r_f_vec)
    return Geometry(
        r_i_vec,
        r_f_vec,
        length,
        direction,
        r_i,
        r_f,
        dot(direction, r_i_vec),
        dot(direction, r_f_vec),
    )


def ln(argument: Scalar) -> Scalar:
    """Return the natural logarithm, in the arithmetic of the argument."""
    return argument.ln() if isinstance(argument, Decimal) else math.log(argument)


def prefactor_like(length: Scalar) -> Scalar:
    """Return mu_0 I / (4 pi) in T m, in the arithmetic of ``length``."""
    return PREFACTOR if isinstance(length, Decimal) else float(PREFACTOR)


def eq4(point: Vector, start: Vector, end: Vector) -> list[Scalar]:
    """Return Eq. (4), A = mu0 I / 4pi e ln[(R_f - R_fpar) / (R_i - R_ipar)], in T m."""
    quantities = geometry(point, start, end)
    prefactor = prefactor_like(quantities.length)
    ratio = (quantities.r_f - quantities.r_f_par) / (quantities.r_i - quantities.r_i_par)
    return scale(prefactor * ln(ratio), quantities.direction)


def eq7(point: Vector, start: Vector, end: Vector) -> list[Scalar]:
    """Return Eq. (7), A = mu0 I / 4pi e ln[(R_i + R_f + L) / (R_i + R_f - L)], in T m."""
    quantities = geometry(point, start, end)
    length, r_i, r_f = quantities.length, quantities.r_i, quantities.r_f
    prefactor = prefactor_like(length)
    return scale(prefactor * ln((r_i + r_f + length) / (r_i + r_f - length)), quantities.direction)


def eq7_f_of_eps(point: Vector, start: Vector, end: Vector) -> list[Scalar]:
    """Return Eq. (7) in its second form, mu0 I / 4pi e f(eps), in T m.

    Here f = ln[(1+eps)/(1-eps)] and eps = L/(R_i+R_f).
    """
    quantities = geometry(point, start, end)
    eps = quantities.length / (quantities.r_i + quantities.r_f)
    prefactor = prefactor_like(quantities.length)
    return scale(prefactor * ln((1 + eps) / (1 - eps)), quantities.direction)


def eq8(point: Vector, start: Vector, end: Vector) -> list[Scalar]:
    """Return Eq. (8), B = mu0 I / 4pi e x R_i 2L(R_i+R_f)/(R_i R_f) 1/((R_i+R_f)^2 - L^2), in T."""
    quantities = geometry(point, start, end)
    length, r_i, r_f = quantities.length, quantities.r_i, quantities.r_f
    prefactor = prefactor_like(length)
    factor = prefactor * 2 * length * (r_i + r_f) / (r_i * r_f) / ((r_i + r_f) ** 2 - length**2)
    return scale(factor, cross(quantities.direction, quantities.r_i_vec))


def eq8_eps_form(point: Vector, start: Vector, end: Vector) -> list[Scalar]:
    """Return the first line of Eq. (8), B = mu0 I / 4pi e x R_i 2 eps / (1 - eps^2) / (R_i R_f).

    The field is in T.
    """
    quantities = geometry(point, start, end)
    r_i, r_f = quantities.r_i, quantities.r_f
    eps = quantities.length / (r_i + r_f)
    prefactor = prefactor_like(quantities.length)
    factor = prefactor * 2 * eps / (1 - eps**2) / (r_i * r_f)
    return scale(factor, cross(quantities.direction, quantities.r_i_vec))


def eq9(point: Vector, start: Vector, end: Vector) -> list[Scalar]:
    """Return Eq. (9), B = mu0 I / 4pi R_i x R_f (R_i+R_f) / (R_i R_f (R_i R_f + R_i . R_f)).

    The field is in T.
    """
    quantities = geometry(point, start, end)
    r_i_vec, r_f_vec, r_i, r_f = (
        quantities.r_i_vec,
        quantities.r_f_vec,
        quantities.r_i,
        quantities.r_f,
    )
    prefactor = prefactor_like(quantities.length)
    factor = prefactor * (r_i + r_f) / (r_i * r_f * (r_i * r_f + dot(r_i_vec, r_f_vec)))
    return scale(factor, cross(r_i_vec, r_f_vec))


def to_decimal(vector: Vector) -> list[Decimal]:
    """Return the components of a vector as exact decimals."""
    return [Decimal(p) for p in vector]


def rel(first: Vector, second: Vector) -> float:
    """Return the vector relative difference |first - second| / |second|.

    Where ``second`` is zero, it returns the absolute difference |first - second|.
    """
    first_decimal = to_decimal(first)
    second_decimal = to_decimal(second)
    second_norm = norm(second_decimal)
    difference = norm(sub(first_decimal, second_decimal))
    return float(difference / second_norm) if second_norm != 0 else float(difference)


def simpson_vector_potential(
    point: Vector, start: Vector, end: Vector, intervals: int = 20000
) -> list[Scalar]:
    """Return Eq. (2) integrated by composite Simpson in double, in T m.

    The integral is mu0 I/4pi L e int_0^1 dlam / |x - x_i - lam L e|.
    """
    segment = [b - a for a, b in zip(start, end, strict=True)]
    length = math.sqrt(dot(segment, segment))
    direction = [p / length for p in segment]
    r_i_vec = sub(point, start)
    r_i_squared = dot(r_i_vec, r_i_vec)
    r_i_par = dot(direction, r_i_vec)

    def integrand(lam: float) -> float:
        """Return the integrand of Eq. (2) at the fraction ``lam`` of the segment, in 1/m."""
        return (r_i_squared - lam * 2 * length * r_i_par + lam**2 * length**2) ** -0.5

    step = 1.0 / intervals
    total = (
        integrand(0)
        + integrand(1)
        + sum((4 if k % 2 else 2) * integrand(k * step) for k in range(1, intervals))
    )
    return scale(float(PREFACTOR) * length * total * step / 3, direction)


def simpson_magnetic_field(
    point: Vector, start: Vector, end: Vector, intervals: int = 20000
) -> list[Scalar]:
    """Return the Biot-Savart integral along the segment by composite Simpson in double, in T.

    The integral is mu0 I/4pi int dl x (x - x')/|x - x'|^3.
    """
    segment = [b - a for a, b in zip(start, end, strict=True)]
    accumulated = [0.0, 0.0, 0.0]
    step = 1.0 / intervals
    for k in range(intervals + 1):
        weight = 1 if k in (0, intervals) else (4 if k % 2 else 2)
        source_point = [a + k * step * s for a, s in zip(start, segment, strict=True)]
        separation = sub(point, source_point)
        crossed = cross(segment, separation)
        distance_cubed = math.sqrt(dot(separation, separation)) ** 3
        accumulated = [
            a + weight * c / distance_cubed for a, c in zip(accumulated, crossed, strict=True)
        ]
    return scale(float(PREFACTOR) * step / 3, accumulated)


def curl_of_eq7(point: Vector, start: Vector, end: Vector) -> list[Scalar]:
    """Return the curl of Eq. (7) by central differences of step 1e-20 m at 60 digits, in T."""
    step = Decimal("1e-20")
    jacobian = []
    for j in range(3):
        forward = list(point)
        backward = list(point)
        forward[j] += step
        backward[j] -= step
        # Row j holds the derivatives of the three components of A along x_j.
        jacobian.append(
            [
                (a - b) / (2 * step)
                for a, b in zip(eq7(forward, start, end), eq7(backward, start, end), strict=True)
            ]
        )
    return [
        jacobian[1][2] - jacobian[2][1],
        jacobian[2][0] - jacobian[0][2],
        jacobian[0][1] - jacobian[1][0],
    ]


def residuals_of_eqs_3_5_6(point: Vector, start: Vector, end: Vector) -> list[Scalar]:
    """Return the residuals of Eqs. (3), (5) and both lines of Eq. (6), in m and m^2."""
    quantities = geometry(point, start, end)
    length, r_i, r_f = quantities.length, quantities.r_i, quantities.r_f
    r_i_par, r_f_par = quantities.r_i_par, quantities.r_f_par
    residual_3 = abs(length - (r_i_par - r_f_par))
    residual_5 = abs((r_f**2 - r_i**2) - (-length * (r_f_par + r_i_par)))
    residual_6_start = abs(r_i_par - ((r_i**2 - r_f**2) / (2 * length) + length / 2))
    residual_6_end = abs(r_f_par - ((r_i**2 - r_f**2) / (2 * length) - length / 2))
    return [residual_3, residual_5, residual_6_start, residual_6_end]


def print_consistency_at(point: Vector) -> None:
    """Print how far the printed equations are from each other at one generic point."""
    start, end = GENERIC_START, GENERIC_END
    sys.stdout.write(
        f"x={[float(p) for p in point]}: "
        f"|Eq4-Eq7|/|Eq7| = {rel(eq4(point, start, end), eq7(point, start, end)):.1e}, "
        f"|Eq7(f)-Eq7| = {rel(eq7_f_of_eps(point, start, end), eq7(point, start, end)):.1e}, "
        f"|Eq9-Eq8|/|Eq8| = {rel(eq9(point, start, end), eq8(point, start, end)):.1e}, "
        f"|Eq8(eps)-Eq8| = {rel(eq8_eps_form(point, start, end), eq8(point, start, end)):.1e}\n"
    )
    end_double, start_double = [float(p) for p in end], [float(p) for p in start]
    point_double = [float(p) for p in point]
    simpson_potential = simpson_vector_potential(point_double, start_double, end_double)
    simpson_field = simpson_magnetic_field(point_double, start_double, end_double)
    sys.stdout.write(
        f"   Eq. (2) by Simpson vs Eq. (7): {rel(simpson_potential, eq7(point, start, end)):.1e}; "
        f"Biot-Savart by Simpson vs Eq. (8): {rel(simpson_field, eq8(point, start, end)):.1e}\n"
    )
    curl = curl_of_eq7(point, start, end)
    sys.stdout.write(f"   curl of Eq. (7) vs Eq. (8): {rel(curl, eq8(point, start, end)):.1e}\n")
    residual_3, residual_5, residual_6_start, residual_6_end = residuals_of_eqs_3_5_6(
        point, start, end
    )
    sys.stdout.write(
        f"   residuals Eq.(3) {float(residual_3):.0e}, Eq.(5) {float(residual_5):.0e}, "
        f"Eq.(6) + {float(residual_6_start):.0e}, - {float(residual_6_end):.0e}\n"
    )


def f_of_eps(eps: Decimal) -> Decimal:
    """Return f(eps) = ln[(1+eps)/(1-eps)] of Eq. (7) at 60 digits."""
    return ((1 + eps) / (1 - eps)).ln()


def print_series() -> None:
    """Print f'(eps) against 2/(1-eps^2), and the series Eq. (10) against f(eps)."""
    sys.stdout.write("\n-- f'(eps) = 2/(1-eps^2) and the series Eq. (10) --\n")
    for eps in [Decimal("0.01"), Decimal("0.3"), Decimal("0.9")]:
        step = Decimal("1e-25")
        fprime = (f_of_eps(eps + step) - f_of_eps(eps - step)) / (2 * step)
        series = 2 * sum(eps ** (2 * i + 1) / (2 * i + 1) for i in range(400))
        sys.stdout.write(
            f"eps={eps}: f'={float(fprime):.15g} vs 2/(1-eps^2)={float(2 / (1 - eps**2)):.15g}; "
            f"series(400 terms) - f = {float(series - f_of_eps(eps)):.1e}\n"
        )


def print_eccentricity() -> None:
    """Print eps beside the eccentricity of the ellipse through x with foci x_i and x_f."""
    sys.stdout.write(
        "\n-- eps is the eccentricity of the ellipse through x with foci x_i, x_f --\n"
    )
    quantities = geometry(GENERIC_POINTS[0], GENERIC_START, GENERIC_END)
    length, r_i, r_f = quantities.length, quantities.r_i, quantities.r_f
    semi_major, focal_distance = (r_i + r_f) / 2, length / 2
    sys.stdout.write(
        f"c/a = {float(focal_distance / semi_major):.15g}, "
        f"eps = L/(Ri+Rf) = {float(length / (r_i + r_f)):.15g}\n"
    )


def print_consistency() -> None:
    """Print section A: the printed equations against each other, their integrals and Eq. (10)."""
    sys.stdout.write(
        "== A. Consistency of the printed equations among themselves (60-digit decimal) ==\n"
    )
    for point in GENERIC_POINTS:
        print_consistency_at(point)
    print_series()
    print_eccentricity()


def print_wire_limits() -> None:
    """Print Eqs. (7) and (8) for a long wire against the field and potential of an infinite one."""
    distance = Decimal(1)
    for half_length in [Decimal(10) ** 4, Decimal(10) ** 8]:
        start = [Decimal(0), Decimal(0), -half_length]
        end = [Decimal(0), Decimal(0), half_length]
        field = eq8([distance, Decimal(0), Decimal(0)], start, end)
        wire = PREFACTOR * 2 / distance  # mu0 I / (2 pi s)
        sys.stdout.write(
            f"Eq. (8), half-length {float(half_length):.0e}, s=1: "
            f"B_y / (mu0 I/2 pi s) - 1 = {float(field[1] / wire - 1):.3e} "
            f"(expected -(s/H)^2/2 = {float(-((distance / half_length) ** 2) / 2):.3e}); "
            f"B_x={float(field[0])}, B_z={float(field[2])}\n"
        )
        potential_near = eq7([Decimal("0.02"), Decimal(0), Decimal(0)], start, end)[2]
        potential_far = eq7([Decimal("0.07"), Decimal(0), Decimal(0)], start, end)[2]
        sys.stdout.write(
            f"   Eq. (7): A_z(0.02) - A_z(0.07) = {float(potential_near - potential_far):.12e} "
            f"vs mu0 I/2pi ln(3.5) = {float(PREFACTOR * 2 * Decimal('3.5').ln()):.12e}\n"
        )


def print_griffiths() -> None:
    """Print Eq. (8) against Griffiths Eq. 5.37, B = mu0 I/(4 pi s)(sin th2 - sin th1)."""
    start = [Decimal(0), Decimal(0), Decimal("-0.3")]
    end = [Decimal(0), Decimal(0), Decimal("1.1")]
    point = [Decimal("0.4"), Decimal(0), Decimal(0)]
    sin_end = Decimal("1.1") / (Decimal("1.1") ** 2 + Decimal("0.16")).sqrt()
    sin_start = Decimal("-0.3") / (Decimal("0.09") + Decimal("0.16")).sqrt()
    griffiths = PREFACTOR / Decimal("0.4") * (sin_end - sin_start)
    sys.stdout.write(
        f"Eq. (8) vs Griffiths 5.37 at s=0.4: {float(eq8(point, start, end)[1]):.15e} "
        f"vs {float(griffiths):.15e}\n"
    )


def print_far_field() -> None:
    """Print Eqs. (7) and (8) on the bisector against mu0 I L/(4 pi r) and mu0 I L/(4 pi r^2)."""
    for distance in [Decimal(10) ** 3, Decimal(10) ** 6]:
        start = [Decimal(0), Decimal(0), Decimal("-0.5")]
        end = [Decimal(0), Decimal(0), Decimal("0.5")]
        field = eq8([distance, Decimal(0), Decimal(0)], start, end)[1]
        potential = eq7([distance, Decimal(0), Decimal(0)], start, end)[2]
        sys.stdout.write(
            f"r={float(distance):.0e}: "
            f"Eq.(8) r^2 B/(mu0 I L/4pi) - 1 = {float(field * distance**2 / PREFACTOR - 1):.2e}, "
            f"Eq.(7) r A/(mu0 I L/4pi) - 1 = {float(potential * distance / PREFACTOR - 1):.2e}\n"
        )


def print_extensions() -> None:
    """Print Eqs. (4), (7) and (8) on both extensions of a segment, on it and at a vertex."""
    sys.stdout.write(
        "\n-- forward extension x = x_f + alpha e: Eq. (4) gives ln(0/0), Eq. (7) finite, "
        "Eq. (8) zero --\n"
    )
    start, end = [Decimal(0), Decimal(0), Decimal(0)], [Decimal(0), Decimal(0), Decimal(1)]
    forward = [Decimal(0), Decimal(0), Decimal(3)]
    quantities = geometry(forward, start, end)
    sys.stdout.write(
        f"Eq. (4) numerator R_f - R_fpar = {quantities.r_f - quantities.r_f_par}, "
        f"denominator R_i - R_ipar = {quantities.r_i - quantities.r_i_par}\n"
    )
    sys.stdout.write(
        f"Eq. (7) / (mu0 I/4pi) = {float(eq7(forward, start, end)[2] / PREFACTOR):.15g}, "
        f"ln(1 + L/alpha) = {math.log(1.5):.15g}\n"
    )
    sys.stdout.write(f"Eq. (8) = {[float(p) for p in eq8(forward, start, end)]}\n")
    sys.stdout.write("-- backward extension x = x_i - alpha e --\n")
    backward = [Decimal(0), Decimal(0), Decimal(-2)]
    quantities = geometry(backward, start, end)
    sys.stdout.write(
        f"Eq. (4) numerator {quantities.r_f - quantities.r_f_par}, "
        f"denominator {quantities.r_i - quantities.r_i_par}; Eq. (7)/(mu0I/4pi) = "
        f"{float(eq7(backward, start, end)[2] / PREFACTOR):.15g}, "
        f"ln(1 + L/alpha) = {math.log(1.5):.15g}\n"
    )
    sys.stdout.write("-- on the segment: eps = 1 --\n")
    quantities = geometry([Decimal(0), Decimal(0), Decimal("0.25")], start, end)
    length, r_i, r_f = quantities.length, quantities.r_i, quantities.r_f
    sys.stdout.write(
        f"eps = {length / (r_i + r_f)}, R_i + R_f - L = {r_i + r_f - length}, "
        f"(R_i+R_f)^2 - L^2 = {(r_i + r_f) ** 2 - length**2}\n"
    )
    quantities = geometry([Decimal(0), Decimal(0), Decimal(0)], start, end)
    sys.stdout.write(
        f"at the start vertex: R_i = {quantities.r_i}, "
        f"eps = {quantities.length / (quantities.r_i + quantities.r_f)}\n"
    )


def print_limits() -> None:
    """Print section B: the limits of the printed equations."""
    sys.stdout.write("\n== B. Limits ==\n")
    print_wire_limits()
    print_griffiths()
    print_far_field()
    print_extensions()


def fig2_point(k: int) -> list[float]:
    """Return the field point k of the 501 of Fig. 2, x = (sqrt5, y, 0) in m."""
    y = 10.0 ** (-7 + 5 * k / FIG2_INTERVALS)
    return [math.sqrt(5.0), y, 0.0]


def print_fig2_decades() -> None:
    """Print the relative error of Eq. (4) in double, decade by decade, and that of Eq. (7)."""
    start_decimal, end_decimal = to_decimal(FIG2_START), to_decimal(FIG2_END)
    decades: dict[int, list[float]] = {}
    worst_eq7 = 0.0
    for k in range(FIG2_INTERVALS + 1):
        point = fig2_point(k)
        reference = eq7(to_decimal(point), start_decimal, end_decimal)  # exact for double inputs
        try:
            error_eq4 = rel(eq4(point, FIG2_START, FIG2_END), reference)
        except (ValueError, ZeroDivisionError):
            error_eq4 = float("nan")
        worst_eq7 = max(worst_eq7, rel(eq7(point, FIG2_START, FIG2_END), reference))
        decades.setdefault(round(math.log10(point[1])), []).append(error_eq4)
    for decade in sorted(decades):
        finite_errors = [error for error in decades[decade] if not math.isnan(error)]
        sys.stdout.write(
            f"y ~ 1e{decade:+d}: Eq. (4) relative error median "
            f"{statistics.median(finite_errors):.1e}, max {max(finite_errors):.1e}  "
            f"({len(finite_errors)} points)\n"
        )
    sys.stdout.write(
        f"Eq. (7) in double at the same {FIG2_INTERVALS + 1} points: "
        f"max relative error {worst_eq7:.1e}\n"
    )


def print_fig2_windows() -> None:
    """Print log10 of the error of Eq. (4) in the windows of ``digitize_fig2.py``, and its fit."""
    start_decimal, end_decimal = to_decimal(FIG2_START), to_decimal(FIG2_END)
    log_points = []
    for k in range(FIG2_INTERVALS + 1):
        point = fig2_point(k)
        error = rel(
            eq4(point, FIG2_START, FIG2_END), eq7(to_decimal(point), start_decimal, end_decimal)
        )
        if error > 0:
            log_points.append((math.log10(point[1]), math.log10(error)))
    for decade in range(-7, -1):
        window = sorted(log_error for log_y, log_error in log_points if abs(log_y - decade) <= 0.15)
        sys.stdout.write(
            f"window y ~ 1e{decade}: log10(err) from {window[0]:.2f} to {window[-1]:.2f}, "
            f"median {statistics.median(window):.2f} ({len(window)} points)\n"
        )
    mean_x = sum(p[0] for p in log_points) / len(log_points)
    mean_y = sum(p[1] for p in log_points) / len(log_points)
    slope = sum((p[0] - mean_x) * (p[1] - mean_y) for p in log_points) / sum(
        (p[0] - mean_x) ** 2 for p in log_points
    )
    sys.stdout.write(
        f"fitted slope {slope:.2f}, intercept at y=1e-2: {mean_y + slope * (-2 - mean_x):.2f}\n"
    )


def print_eq4_breakdown() -> None:
    """Print the numerator and denominator of Eq. (4) in double where it breaks down."""
    sqrt5 = math.sqrt(5.0)
    for y in [3e-7, 1e-7, 5e-8, 3e-8, 2e-8, 1.5e-8, 1e-8]:
        quantities = geometry([sqrt5, y, 0.0], FIG2_START, FIG2_END)
        numerator = quantities.r_f - quantities.r_f_par
        denominator = quantities.r_i - quantities.r_i_par
        try:
            logarithm: float | str = math.log(numerator / denominator)
        except (ValueError, ZeroDivisionError) as exc:
            logarithm = f"fails ({type(exc).__name__})"
        sys.stdout.write(
            f"y={y:.1e}: Eq. (4) numerator {numerator:.3e}, denominator {denominator:.3e}, "
            f"ln -> {logarithm}\n"
        )
    sys.stdout.write(f"sqrt(machine epsilon of IEEE double) = {math.sqrt(2.0**-52):.2e}\n")
    sys.stdout.write(
        "exact value at y -> 0 (forward extension, alpha = sqrt5 - 1): "
        f"ln(1 + 1/alpha) = {math.log(1 + 1 / (sqrt5 - 1)):.6f}\n"
    )


def print_fig2() -> None:
    """Print section C: the relative error of Eq. (4) in double at the points of Fig. 2."""
    sys.stdout.write(
        "\n== C. Fig. 2: relative error of Eq. (4) in double at x = (sqrt5, y, 0), "
        "segment (0,0,0)-(1,0,0) ==\n"
    )
    print_fig2_decades()
    print_fig2_windows()
    print_eq4_breakdown()


def double_error(equation: Equation, point: Vector, reference: Equation) -> str:
    """Return the relative error of ``equation`` in double beside the 2 m segment.

    The reference is ``reference`` at 60 digits for the same double inputs. Where the
    equation fails in double, it returns the name of the exception instead.
    """
    try:
        error = rel(
            equation(point, TWO_METRE_START, TWO_METRE_END),
            reference(to_decimal(point), to_decimal(TWO_METRE_START), to_decimal(TWO_METRE_END)),
        )
    except (ValueError, ZeroDivisionError) as exc:
        return f"fails ({type(exc).__name__})"
    return f"{error:.1e}"


def print_double_forms() -> None:
    """Print section D: the error of Eqs. (7), (8) and (9) evaluated as printed, in double."""
    sys.stdout.write("\n== D. Printed forms in double: where they lose digits ==\n")
    for distance in [1e-2, 1e-5, 1e-7, 3e-8, 1e-8]:
        point = [distance, 0.0, 0.0]
        sys.stdout.write(
            f"beside the middle of a 2 m segment, s={distance:.0e}: Eq.(7) in double, "
            f"rel err {double_error(eq7, point, eq7)}; Eq.(8) {double_error(eq8, point, eq8)}; "
            f"Eq.(9) {double_error(eq9, point, eq8)}\n"
        )
    for distance in [1e4, 1e8, 1e12, 1e17]:
        point = [distance, 0.0, 0.0]
        sys.stdout.write(
            f"far on the bisector, r={distance:.0e}: Eq.(7) in double, "
            f"rel err {double_error(eq7, point, eq7)}; Eq.(8) {double_error(eq8, point, eq8)}; "
            f"Eq.(9) {double_error(eq9, point, eq8)}\n"
        )
    for distance in [1e4, 1e8, 1e12]:
        point = [distance * 0.6, distance * 0.48, distance * 0.64 + 0.3]
        sys.stdout.write(
            f"far, oblique, r={distance:.0e}: Eq.(7) {double_error(eq7, point, eq7)}; "
            f"Eq.(8) {double_error(eq8, point, eq8)}; Eq.(9) {double_error(eq9, point, eq8)}\n"
        )


def main() -> None:
    """Print sections A to D of the checks of the printed equations."""
    print_consistency()
    print_limits()
    print_fig2()
    print_double_forms()


if __name__ == "__main__":
    main()
