"""What Ortner, Leitner and Slanovc, Magnetism 3, 11 (2023) print.

The sheet is ``validation/audits/ortner_2023.md``. Run it from the repository root with the
system Python, which has mpmath::

    python3 -I validation/audits/ortner_2023_checks/check_printed.py

It extracts the text of the paper, ``.reference/papers/a22d6b22adc5dd5249c49cecf63443616743.pdf``,
with ``pdftotext -layout`` into ``output/audits/ortner_2023/ortner_2023.txt``, reads the
coefficient tables of Appendix A.2 from it, and writes what it finds to
``output/audits/ortner_2023/printed_values.json``. It uses the standard library and mpmath
only, nothing from ``bforge``. Each printed algorithm is transcribed line by line from the
rendered page images (journal pp. 23-30, PDF pp. 13-20), with the names of its listing. The
references are independent of the paper: mpmath's complete elliptic integrals at 50 digits,
and mpmath quadrature of the Biot-Savart integral for a loop of radius 1 with a
counter-clockwise current (dl = (-sin t, cos t, 0) dt).
"""

import json
import math
import re
import subprocess
from collections.abc import Callable
from pathlib import Path
from typing import Any

import mpmath as mp

mp.mp.dps = 50

REPOSITORY_ROOT = Path(__file__).resolve().parents[3]
PDF_PATH = REPOSITORY_ROOT / ".reference" / "papers" / "a22d6b22adc5dd5249c49cecf63443616743.pdf"
OUTPUT_DIRECTORY = REPOSITORY_ROOT / "output" / "audits" / "ortner_2023"
TEXT_PATH = OUTPUT_DIRECTORY / "ortner_2023.txt"
REPORT_PATH = OUTPUT_DIRECTORY / "printed_values.json"

Number = float | mp.mpf
Series = dict[str, list[dict[str, float]]]
Report = dict[str, Any]


def cel_a3(
    kc: Number,
    p: Number,
    c: Number,
    s: Number,
    sqrt: Callable[[Number], Number] = math.sqrt,
    pi: Number = math.pi,
    errtol: Number = 0.000001,
) -> tuple[Number, int]:
    """Return cel of Appendix A.3 (journal pp. 28-29) and the passes its loop took.

    The listing is verbatim apart from returning the pass count.
    """
    if kc == 0:
        raise RuntimeError("FAIL")
    k = abs(kc)
    pp = p
    cc = c
    ss = s
    em = 1.0
    if p > 0:
        pp = sqrt(p)
        ss = s / pp
    else:
        f = kc * kc
        q = 1.0 - f
        g = 1.0 - pp
        f = f - pp
        q = q * (ss - c * pp)
        pp = sqrt(f / g)
        cc = (c - ss) / g
        ss = -q / (g * g * pp) + cc * pp
    f = cc
    cc = cc + ss / pp
    g = k / pp
    ss = 2 * (ss + f * g)
    pp = g + pp
    g = em
    em = k + em
    kk = k
    passes = 0
    while abs(g - k) > g * errtol:
        k = 2 * sqrt(kk)
        kk = k * em
        f = cc
        cc = cc + ss / pp
        g = kk / pp
        ss = 2 * (ss + f * g)
        pp = g + pp
        g = em
        em = k + em
        passes += 1
    return (pi / 2) * (ss + cc * em) / (em * (em + pp)), passes


def celx_a4(
    k2: float,
    q2: float,
    sqrt: Callable[[float], float] = math.sqrt,
    half_pi: float = 1.5707963267948966,
    tol: float = 1e-8,
) -> tuple[float, int]:
    """Return cel* of Appendix A.4 (journal p. 29) and the passes its loop took."""
    qc = sqrt(q2)
    p = 1 + qc
    g = 1
    cc = k2 * k2
    ss = 2 * cc * (qc / (qc + 1))
    em = p
    kk = qc
    passes = 0
    while abs(g - qc) >= g * tol:
        qc = 2 * sqrt(kk)
        kk = qc * em
        f = cc
        cc = cc + ss / p
        g = kk / p
        ss = 2 * (ss + f * g)
        p = p + g
        g = em
        em = em + qc
        passes += 1
    return half_pi * (ss + cc * em) / (em * (em + p)), passes


def celxx_a5(
    rho: float,
    k2: float,
    q2: float,
    sqrt: Callable[[float], float] = math.sqrt,
    half_pi: float = 1.5707963267948966,
    tol: float = 1e-8,
) -> tuple[float, int]:
    """Return cel** of Appendix A.5 (journal p. 30) and the passes its loop took."""
    qc = sqrt(q2)
    p = 1 + qc
    g = 1
    cc = k2 * (k2 - (q2 + 1) / rho)
    ss = 2 * k2 * qc * (k2 / (1 + qc) - (qc + 1) / rho)
    em = p
    kk = qc
    passes = 0
    while abs(g - qc) >= g * tol:
        qc = 2 * sqrt(kk)
        kk = qc * em
        f = cc
        cc = cc + ss / p
        g = kk / p
        ss = 2 * (ss + f * g)
        p = p + g
        g = em
        em = em + qc
        passes += 1
    return half_pi * (ss + cc * em) / (em * (em + p)), passes


def k2_q2(rho: Number, z: Number) -> tuple[Number, Number]:
    """Return k^2 and q^2 of Eq. (5), journal p. 15, as computed in Appendix A.1 lines 8-12."""
    z_squared = z * z
    denominator = z_squared + (rho + 1) ** 2
    return 4 * rho / denominator, (z_squared + (rho - 1) ** 2) / denominator


def field_stable_float(rho: float, z: float) -> tuple[float, float]:
    """Return Eqs. (17a) and (17b) as printed, with cel* and cel** of A.4 and A.5, in B0."""
    k2, q2 = k2_q2(rho, z)
    k = math.sqrt(k2)
    cel_star, _ = celx_a4(k2, q2)
    cel_star_star, _ = celxx_a5(rho, k2, q2)
    b_rho = z / rho * k / (q2 * math.sqrt(rho)) * cel_star
    b_z = k / (q2 * math.sqrt(rho)) * cel_star_star
    return b_rho, b_z


def field_classic_mp(rho: Number, z: Number) -> tuple[mp.mpf, mp.mpf]:
    """Return Eqs. (5a) and (5b) as printed, at 50 digits, in B0. K and E take m = k^2."""
    rho, z = mp.mpf(rho), mp.mpf(z)
    k2, q2 = k2_q2(rho, z)
    k = mp.sqrt(k2)
    big_k, big_e = mp.ellipk(k2), mp.ellipe(k2)
    xi0 = (1 + q2) * big_e - 2 * q2 * big_k
    xi1 = 2 * q2 * big_k - (1 + q2 - k2 / rho) * big_e
    return k / mp.sqrt(rho) * z / rho / q2 * xi0, k / mp.sqrt(rho) / q2 * xi1


def breakpoints(rho: mp.mpf, z: mp.mpf) -> list[mp.mpf]:
    """Return the breakpoints of the quadrature in t, at decades of the distance to the wire."""
    distance = mp.sqrt((mp.mpf(rho) - 1) ** 2 + mp.mpf(z) ** 2)
    points = [mp.mpf(0)]
    scale = distance
    while scale < mp.pi:
        if scale > 0:
            points.append(scale)
        scale *= 10
    points.append(mp.pi)
    return points


def field_biot_savart_mp(rho: Number, z: Number) -> tuple[mp.mpf, mp.mpf]:
    """Return the field by Biot-Savart quadrature, in B0 = mu0 I / (8 pi a)."""
    rho, z = mp.mpf(rho), mp.mpf(z)

    def cube(t: mp.mpf) -> mp.mpf:
        """Return the cube of the distance from the point to the wire at angle ``t``."""
        return (rho * rho + 1 - 2 * rho * mp.cos(t) + z * z) ** mp.mpf(1.5)

    points = breakpoints(rho, z)
    # B = mu0 I / (4 pi a) times the integral over 0 to 2 pi, whose integrand is even in t.
    b_rho = 4 * mp.quad(lambda t: z * mp.cos(t) / cube(t), points)
    b_z = 4 * mp.quad(lambda t: (1 - rho * mp.cos(t)) / cube(t), points)
    return b_rho, b_z


def potential_biot_savart_mp(rho: Number, z: Number) -> mp.mpf:
    """Return A_phi / (mu0 I) = (1 / 4 pi) times the integral of cos t / |r - r'| dt."""
    rho, z = mp.mpf(rho), mp.mpf(z)
    points = breakpoints(rho, z)
    integral = 2 * mp.quad(
        lambda t: mp.cos(t) / mp.sqrt(rho * rho + 1 - 2 * rho * mp.cos(t) + z * z), points
    )
    return integral / (4 * mp.pi)


def potential_jackson_mp(rho: Number, z: Number) -> mp.mpf:
    """Return the formula the loop_vector_potential docstring takes from Jackson Eq. (5.37)."""
    rho, z = mp.mpf(rho), mp.mpf(z)
    k2, _ = k2_q2(rho, z)
    d2 = mp.sqrt((1 + rho) ** 2 + z * z)
    bracket = ((2 - k2) * mp.ellipk(k2) - 2 * mp.ellipe(k2)) / k2
    return bracket / (mp.pi * d2)


def dipole(rho: float, z: float) -> tuple[float, float]:
    """Return the dipole field of Eq. (8), journal p. 17, in B0."""
    factor = 2 * math.pi / (rho * rho + z * z) ** 2.5
    return factor * 3 * rho * z, factor * (2 * z * z - rho * rho)


# Terms of the coefficient tables of Appendix A.2, parsed from the text of journal pp. 24-28.
TERM = re.compile(r"([+-]?)(\d+\.\d*(?:e[+-]?\d+)?)(\*(rho|log_q2))?")


def parse_rows(lines: list[str]) -> list[dict[str, float]]:
    """Return the constant, rho and log_q2 coefficient of each line of a table."""
    rows = []
    for line in lines:
        body = re.sub(r"^\s*\d+\s+", "", line).split("#")[0]
        body = body.replace(" ", "").replace("\u2212", "-").rstrip(",")
        terms = {"": 0.0, "rho": 0.0, "log_q2": 0.0}
        for sign, number, _, name in TERM.findall(body):
            terms[name or ""] += float(sign + number)
        rows.append(terms)
    return rows


def extract_text() -> None:
    """Write the text of the paper, laid out as on the page, to ``TEXT_PATH``."""
    OUTPUT_DIRECTORY.mkdir(parents=True, exist_ok=True)
    subprocess.run(["pdftotext", "-layout", str(PDF_PATH), str(TEXT_PATH)], check=True)


def load_series() -> Series:
    """Return the five coefficient tables of Appendix A.2 from the text of the paper."""
    with TEXT_PATH.open(encoding="utf-8") as handle:
        lines = handle.read().split("\n")

    def block(first: int, last: int) -> list[dict[str, float]]:
        """Return the rows of the lines ``first`` to ``last``, 1-based and inclusive."""
        return parse_rows(lines[first - 1 : last])

    series = {
        "br_k": block(719, 747),
        "br_q": block(782, 813),
        "bz_k": block(847, 876),
        "bz_q_p": block(911, 942),
        "bz_q_q": [*block(945, 975), {"": 0.0, "rho": 0.0, "log_q2": 0.0}],
    }
    assert [len(series[key]) for key in series] == [29, 32, 30, 32, 32], series
    return series


def horner(values: list[mp.mpf], variable: mp.mpf) -> mp.mpf:
    """Return the polynomial of coefficients ``values``, highest power first, at ``variable``."""
    result = values[0]
    for value in values[1:]:
        result = result * variable + value
    return result


def br_taylor_k(series: Series, rho: mp.mpf, z: mp.mpf, first: int = 0) -> mp.mpf:
    """Return Br_taylor_k of Appendix A.2, in mT, without the ``first`` highest orders.

    ``first`` = 20 keeps k**21 and below.
    """
    k2, q2 = k2_q2(rho, z)
    k = mp.sqrt(k2)
    total = horner([mp.mpf(row[""]) for row in series["br_k"][first:]], k2)
    return total * k2 * k2 * k * z / rho ** mp.mpf(1.5) / q2


def br_taylor_q(series: Series, rho: mp.mpf, z: mp.mpf, first: int = 0) -> mp.mpf:
    """Return Br_taylor_q of Appendix A.2, in mT, without the ``first`` highest orders."""
    k2, q2 = k2_q2(rho, z)
    k = mp.sqrt(k2)
    log_q2 = mp.log(q2)
    rows = series["br_q"][first:]
    total = horner([mp.mpf(row[""]) + mp.mpf(row["log_q2"]) * log_q2 for row in rows], q2)
    return total * k * z / rho ** mp.mpf(1.5) / q2


def bz_taylor_k(series: Series, rho: mp.mpf, z: mp.mpf) -> mp.mpf:
    """Return Bz_taylor_k of Appendix A.2, in mT."""
    k2, q2 = k2_q2(rho, z)
    k = mp.sqrt(k2)
    total = horner([mp.mpf(row["rho"]) * rho + mp.mpf(row[""]) for row in series["bz_k"]], k2)
    return total * (-k / rho ** mp.mpf(1.5) / q2 * k2)


def to_float_pair(pair: tuple[mp.mpf, mp.mpf]) -> list[float]:
    """Return a pair of mpmath numbers as floats."""
    return [float(pair[0]), float(pair[1])]


def relative(computed: Number, reference: mp.mpf) -> float:
    """Return the relative difference of ``computed`` from ``reference``."""
    return float(abs(mp.mpf(computed) - reference) / abs(reference))


def cel_definition(kc: float, c: float, s: float) -> mp.mpf:
    """Return Eq. (13) with p = 1 by mpmath quadrature."""
    return mp.quad(
        lambda t: (
            (c * mp.cos(t) ** 2 + s * mp.sin(t) ** 2)
            / mp.sqrt(mp.cos(t) ** 2 + mp.mpf(kc) ** 2 * mp.sin(t) ** 2)
        ),
        [0, mp.pi / 4, mp.pi / 2 - mp.mpf(kc) * 10, mp.pi / 2] if kc < 0.01 else [0, mp.pi / 2],
    )


def a3_vs_eq13() -> list[dict[str, Any]]:
    """Return A.3 with the printed and a tighter tolerance against Eq. (13) with p = 1."""
    cel_rows = []
    for kc, c, s in [
        (0.5, 1.0, 1.0),
        (0.9, 1.0, 0.3),
        (0.1, -1.0, 1.0),
        (0.3, 0.2, -0.7),
        (1e-6, 1.0, 1.0),
    ]:
        definition = cel_definition(kc, c, s)
        value_printed, passes_printed = cel_a3(kc, 1.0, c, s)
        value_tight, _ = cel_a3(kc, 1.0, c, s, errtol=1e-8)
        cel_rows.append(
            {
                "kc": kc,
                "c": c,
                "s": s,
                "definition": float(definition),
                "a3_errtol_1e-6": value_printed,
                "rel_err_errtol_1e-6": relative(value_printed, definition),
                "passes_errtol_1e-6": passes_printed,
                "a3_errtol_1e-8": value_tight,
                "rel_err_errtol_1e-8": relative(value_tight, definition),
            }
        )
    return cel_rows


def eq14_identity() -> list[dict[str, Any]]:
    """Return A.3 at 50 digits against Eq. (14) with mpmath's K and E."""
    identity_rows = []
    for m_param, lam, mu in [
        (0.36, 1.0, 0.0),
        (0.36, 0.0, 1.0),
        (0.75, -2.0, 1.5),
        (0.99, 0.7, -0.2),
    ]:
        left = lam * mp.ellipk(m_param) + mu * mp.ellipe(m_param)
        right, _ = cel_a3(
            mp.sqrt(1 - mp.mpf(m_param)),
            mp.mpf(1),
            mp.mpf(lam + mu),
            lam + mu * (1 - mp.mpf(m_param)),
            sqrt=mp.sqrt,
            pi=mp.pi,
            errtol=mp.mpf("1e-30"),
        )
        identity_rows.append(
            {"m": m_param, "lambda": lam, "mu": mu, "rel_diff": relative(right, left)}
        )
    return identity_rows


def a4_a5_vs_eq5() -> list[dict[str, Any]]:
    """Return A.4 and A.5 against Eqs. (15), (16) and the brackets of Eq. (5)."""
    xi_rows = []
    for rho, z in [(0.5, 0.5), (2.0, 1.0), (0.01, 100.0), (1.0, 1e-3), (0.2, 0.0)]:
        k2, q2 = k2_q2(mp.mpf(rho), mp.mpf(z))
        big_k, big_e = mp.ellipk(k2), mp.ellipe(k2)
        xi0 = (1 + q2) * big_e - 2 * q2 * big_k
        xi1_eq5b = 2 * q2 * big_k - (1 + q2 - k2 / rho) * big_e
        eq16 = cel_a3(
            mp.sqrt(q2),
            mp.mpf(1),
            k2 * (1 - 1 / mp.mpf(rho)),
            -k2 * q2 * (1 + 1 / mp.mpf(rho)),
            sqrt=mp.sqrt,
            pi=mp.pi,
            errtol=mp.mpf("1e-30"),
        )[0]
        eq18 = k2 / rho * big_e - xi0
        k2f, q2f = k2_q2(rho, z)
        a4, a4_passes = celx_a4(k2f, q2f)
        a5, a5_passes = celxx_a5(rho, k2f, q2f)
        xi_rows.append(
            {
                "rho": rho,
                "z": z,
                "k2": float(k2),
                "xi0_eq5a": float(xi0),
                "celx_a4": a4,
                "a4_rel_err": relative(a4, xi0),
                "a4_passes": a4_passes,
                "xi1_eq5b": float(xi1_eq5b),
                "eq16_cel": float(eq16),
                "eq18_rhs": float(eq18),
                "celxx_a5": a5,
                "a5_passes": a5_passes,
                "a5_over_xi1_eq5b": float(a5 / xi1_eq5b),
                "a5_rel_err_vs_eq16": relative(a5, eq16),
            }
        )
    return xi_rows


def field_rows() -> list[dict[str, Any]]:
    """Return Eq. (17) as printed against Eq. (5) at 50 digits and Biot-Savart quadrature."""
    points = [
        (1e-3, 0.0),
        (0.01, 100.0),
        (0.5, 0.5),
        (2.0, 1.0),
        (0.375, 0.3125),
        (1.0, 1e-3),
        (0.99, 0.0),
        (100.0, 0.0),
        (1e-8, 1e-8),
        (5.0, 5.0),
        (1e3, 1e4),
        (1.0 - 1e-9, 0.0),
    ]
    rows = []
    for rho, z in points:
        classic = field_classic_mp(rho, z)
        biot = field_biot_savart_mp(rho, z)
        stable = field_stable_float(rho, z)
        rows.append(
            {
                "rho": rho,
                "z": z,
                "classic_eq5": to_float_pair(classic),
                "biot_savart": to_float_pair(biot),
                "eq5_vs_biot_rel": [
                    relative(classic[0], biot[0]) if biot[0] != 0 else None,
                    relative(classic[1], biot[1]),
                ],
                "eq17_printed": list(stable),
                "eq17_brho_rel_err": relative(stable[0], classic[0]) if classic[0] != 0 else None,
                "eq17_bz_over_eq5": float(stable[1] / classic[1]),
                "minus_eq17_bz_rel_err": relative(-stable[1], classic[1]),
            }
        )
    return rows


def centre() -> dict[str, Any]:
    """Return the limit of Eq. (5b) and (17b) as printed at the centre, against 4 pi B0.

    4 pi B0 is mu0 I / (2 a).
    """
    report = {
        "expected_4pi": 4 * math.pi,
        "eq5_at_rho_1e-12": to_float_pair(field_classic_mp(1e-12, 0.0)),
        "eq17_printed_at_rho_1e-12": list(field_stable_float(1e-12, 0.0)),
        "eq17_at_rho_0": "division by zero",
    }
    try:
        field_stable_float(0.0, 0.5)
    except ZeroDivisionError as error:
        report["eq17_on_axis_rho_0"] = f"ZeroDivisionError: {error}"
    return report


def sign_witnesses(series: Series) -> dict[str, float]:
    """Return B_z of the paper's other expressions and of (17b) at rho = 1e-3, z = 0.5."""
    rho, z = mp.mpf("1e-3"), mp.mpf("0.5")
    return {
        "eq5b": float(field_classic_mp(rho, z)[1]),
        "eq8_dipole": dipole(1e-3, 0.5)[1],
        "a2_bz_taylor_k_over_B0": float(bz_taylor_k(series, rho, z) / mp.mpf("0.05")),
        "eq17b_printed": field_stable_float(1e-3, 0.5)[1],
        "biot_savart": float(field_biot_savart_mp(rho, z)[1]),
    }


def a2_vs_eq5(series: Series) -> list[dict[str, Any]]:
    """Return A.2 against Eq. (5); A.2 is in mT with B0 = 0.05, since A.1 line 18 divides by 20."""
    taylor_rows = []
    for rho, z in [(0.01, 100.0), (0.05, 0.3), (2.0, 3.0)]:
        rho_m, z_m = mp.mpf(rho), mp.mpf(z)
        exact = field_classic_mp(rho_m, z_m)
        taylor_rows.append(
            {
                "rho": rho,
                "z": z,
                "k2": float(k2_q2(rho_m, z_m)[0]),
                "br_taylor_k_rel": relative(
                    br_taylor_k(series, rho_m, z_m) / mp.mpf("0.05"), exact[0]
                ),
                "bz_taylor_k_rel": relative(
                    bz_taylor_k(series, rho_m, z_m) / mp.mpf("0.05"), exact[1]
                ),
            }
        )
    return taylor_rows


def first_k_exceeding(series: Series, order_first: int, digits: int, kind: str) -> float | None:
    """Return the k at which a radial series of A.2 crosses ``digits`` correct digits.

    For ``kind`` "k" it is the last k before the error exceeds 10^-digits, and for "q" the
    first k at which it falls below. The ratio of series to exact depends on k only.
    """
    step = mp.mpf("0.0025")
    k = step
    while k < 1:
        k2 = k * k
        rho = mp.mpf(1)  # Any rho; z is chosen so that k matches: k2 = 4 / (z^2 + 4).
        z = mp.sqrt(4 / k2 - 4)
        exact = field_classic_mp(rho, z)[0]
        if kind == "k":
            approx = br_taylor_k(series, rho, z, order_first) / mp.mpf("0.05")
        else:
            approx = br_taylor_q(series, rho, z, order_first) / mp.mpf("0.05")
        error = abs(approx - exact) / abs(exact)
        if kind == "k" and error > mp.mpf(10) ** (-digits):
            return float(k - step)
        if kind == "q" and error < mp.mpf(10) ** (-digits):
            return float(k)
        k += step
    return None


def table_a1_radial(series: Series) -> dict[str, dict[int, dict[int, float | None]]]:
    """Return the thresholds of Table A1 (journal p. 28) for the radial series."""
    table: dict[str, dict[int, dict[int, float | None]]] = {"br_taylor_k": {}, "br_taylor_q": {}}
    for order, first in [(21, 20), (41, 10), (61, 0)]:
        table["br_taylor_k"][order] = {
            digits: first_k_exceeding(series, first, digits, "k") for digits in (8, 10, 12)
        }
    for order, first in [(20, 20), (40, 10), (60, 0)]:
        table["br_taylor_q"][order] = {
            digits: first_k_exceeding(series, first, digits, "q") for digits in (8, 10, 12)
        }
    return table


def a4_passes_vs_k2() -> list[dict[str, float]]:
    """Return the passes of the A.4 stopping test, to compare with Figure 8a (journal p. 22)."""
    pass_rows = []
    for exponent in [
        -12,
        -9,
        -8.5,
        -8,
        -7.7,
        -7,
        -5,
        -4,
        -3.5,
        -3.26,
        -3,
        -2,
        -1.5,
        -1.05,
        -1,
        -0.5,
        -0.15,
        -0.1,
        -0.01,
    ]:
        k2 = 10.0**exponent
        pass_rows.append({"k2": k2, "a4_passes": celx_a4(k2, 1.0 - k2)[1]})
    return pass_rows


def fixed_pass_truncation() -> list[dict[str, Any]]:
    """Return the error of K = cel(q, 1, 1, 1) after a fixed number of passes, at 50 digits.

    BForge takes 10 passes and no stopping test; this is the truncation error after n passes
    in exact arithmetic at small complementary modulus.
    """
    truncation = []
    for kc in ["1e-15", "4.4e-16", "1e-12", "1e-6", "1e-3", "0.1"]:
        kc_m = mp.mpf(kc)
        exact = mp.ellipk(1 - kc_m * kc_m)
        errors = {}
        em, kk, cc, ss, pp = 1 + kc_m, kc_m, mp.mpf(2), 2 * (1 + kc_m), 1 + kc_m
        for n in range(1, 13):
            k = 2 * mp.sqrt(kk)
            kk = k * em
            f = cc
            cc = cc + ss / pp
            g = kk / pp
            ss = 2 * (ss + f * g)
            pp = g + pp
            em = k + em
            value = (mp.pi / 2) * (ss + cc * em) / (em * (em + pp))
            errors[n] = float(abs(value - exact) / exact)
        truncation.append({"kc": kc, "rel_err_after_n_passes": errors})
    return truncation


def potential_rows() -> list[dict[str, Any]]:
    """Return Eq. (14) applied to the Jackson bracket against Biot-Savart quadrature."""
    rows = []
    for rho, z in [(0.5, 0.0), (0.375, 0.3125), (2.0, 1.0), (1e-3, 0.5), (0.01, 100.0)]:
        quadrature = potential_biot_savart_mp(rho, z)
        jackson = potential_jackson_mp(rho, z)
        _, q2 = k2_q2(mp.mpf(rho), mp.mpf(z))
        d2 = mp.sqrt((1 + mp.mpf(rho)) ** 2 + mp.mpf(z) ** 2)
        via_cel = cel_a3(
            mp.sqrt(q2),
            mp.mpf(1),
            mp.mpf(-1),
            mp.mpf(1),
            sqrt=mp.sqrt,
            pi=mp.pi,
            errtol=mp.mpf("1e-30"),
        )[0] / (mp.pi * d2)
        rows.append(
            {
                "rho": rho,
                "z": z,
                "quadrature_A_over_mu0I": float(quadrature),
                "jackson_rel_diff": relative(jackson, quadrature),
                "cel_m1_1_rel_diff": relative(via_cel, quadrature),
            }
        )
    return rows


def dipole_rho_100() -> list[dict[str, float]]:
    """Return the error of the dipole at rho = 100 (text p. 17: "still above 1e-4")."""
    rows = []
    for z in [0.0, 10.0, 100.0]:
        exact = field_classic_mp(100.0, z)
        approx = dipole(100.0, z)
        norm = mp.sqrt(exact[0] ** 2 + exact[1] ** 2)
        rows.append(
            {
                "rho": 100.0,
                "z": z,
                "vector_rel_err": float(
                    mp.sqrt((approx[0] - exact[0]) ** 2 + (approx[1] - exact[1]) ** 2) / norm
                ),
            }
        )
    return rows


def main() -> None:
    """Write every check of the printed equations and listings to ``REPORT_PATH``."""
    extract_text()
    series = load_series()
    report: Report = {
        "series_first_rows": {key: series[key][0] for key in series},
        "series_last_rows": {key: series[key][-1] for key in series},
        "a3_vs_eq13": a3_vs_eq13(),
        "eq14_identity": eq14_identity(),
        "a4_a5_vs_eq5": a4_a5_vs_eq5(),
        "field": field_rows(),
        "centre": centre(),
        "sign_witnesses_rho_1e-3_z_0.5": sign_witnesses(series),
        "a2_vs_eq5": a2_vs_eq5(series),
        "table_a1_radial": table_a1_radial(series),
        "a4_passes_vs_k2": a4_passes_vs_k2(),
        "fixed_pass_truncation": fixed_pass_truncation(),
        "potential": potential_rows(),
        "dipole_rho_100": dipole_rho_100(),
    }
    with REPORT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(report, handle, indent=1)


if __name__ == "__main__":
    main()
