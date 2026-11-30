"""Field and potential of a loop at 50 digits, without ``bforge``.

The sheet is ``validation/audits/ortner_2023.md``. Run it from the repository root with the
system Python, which has mpmath::

    python3 -I validation/audits/ortner_2023_checks/make_reference_points.py

It writes ``output/audits/ortner_2023/reference_points.json``, which ``check_bforge.py``
reads. For each of 35 Cartesian points it stores the field and the vector potential of
Eq. (5) of Ortner et al. (2023), which ``check_printed.py`` confirms against Biot-Savart
quadrature, evaluated with mpmath at the exact float64 inputs, in SI with
MU_0 = 1.25663706127e-6 H/m. It also stores the paper's Eq. (17) as printed (A.4, A.5) in
float64, so that ``bforge`` can be compared with the printed formula itself.
"""

import json
import math
from pathlib import Path

import mpmath as mp

mp.mp.dps = 50
MU_0 = mp.mpf("1.25663706127e-6")
OUTPUT_DIRECTORY = Path(__file__).resolve().parents[3] / "output" / "audits" / "ortner_2023"
OUTPUT_PATH = OUTPUT_DIRECTORY / "reference_points.json"
Case = dict[str, object]

# (rho, z) in units of the loop radius, at azimuth 0, radius 1 m and current 1 A.
UNIT_POINTS = [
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
    (0.49, 0.2),
    (0.51, 0.2),
    (1.0 - 1e-6, 0.0),
    (1.0, 1e-6),
    (1.0, 1e-9),
    (1e5, 3e5),
]


def celx_a4(k2: float, q2: float) -> float:
    """Return cel* of Appendix A.4 at k^2 = ``k2`` and q^2 = ``q2``, with the listing's names."""
    qc = math.sqrt(q2)
    p = 1 + qc
    g = 1
    cc = k2 * k2
    ss = 2 * cc * (qc / (qc + 1))
    em = p
    kk = qc
    while math.fabs(g - qc) >= g * 1e-8:
        qc = 2 * math.sqrt(kk)
        kk = qc * em
        f = cc
        cc = cc + ss / p
        g = kk / p
        ss = 2 * (ss + f * g)
        p = p + g
        g = em
        em = em + qc
    return 1.5707963267948966 * (ss + cc * em) / (em * (em + p))


def celxx_a5(rho: float, k2: float, q2: float) -> float:
    """Return cel** of Appendix A.5 at ``rho`` in loop radii, with the listing's names."""
    qc = math.sqrt(q2)
    p = 1 + qc
    g = 1
    cc = k2 * (k2 - (q2 + 1) / rho)
    ss = 2 * k2 * qc * (k2 / (1 + qc) - (qc + 1) / rho)
    em = p
    kk = qc
    while math.fabs(g - qc) >= g * 1e-8:
        qc = 2 * math.sqrt(kk)
        kk = qc * em
        f = cc
        cc = cc + ss / p
        g = kk / p
        ss = 2 * (ss + f * g)
        p = p + g
        g = em
        em = em + qc
    return 1.5707963267948966 * (ss + cc * em) / (em * (em + p))


def printed_eq17_si(
    x: float, y: float, z: float, radius: float, current: float
) -> list[float] | None:
    """Return Eq. (17) as printed, in T, at the point (``x``, ``y``, ``z``) in m.

    The loop has radius ``radius`` in m and current ``current`` in A, and
    B0 = mu0 I / (8 pi a). On the axis it returns None, since A.5 divides by rho there.
    """
    rho = math.hypot(x, y) / radius
    zbar = z / radius
    if rho == 0:
        return None
    denominator = zbar * zbar + (rho + 1) ** 2
    k2 = 4 * rho / denominator
    q2 = (zbar * zbar + (rho - 1) ** 2) / denominator
    k = math.sqrt(k2)
    b0 = 1.25663706127e-6 * current / (8 * math.pi * radius)
    b_rho = b0 * zbar / rho * k / (q2 * math.sqrt(rho)) * celx_a4(k2, q2)
    b_z = b0 * k / (q2 * math.sqrt(rho)) * celxx_a5(rho, k2, q2)
    cos_phi, sin_phi = x / (rho * radius), y / (rho * radius)
    return [b_rho * cos_phi, b_rho * sin_phi, b_z]


def reference_si(
    x: float, y: float, z: float, radius: float, current: float
) -> tuple[list[mp.mpf], list[mp.mpf]]:
    """Return the field in T and the vector potential in T m of Eq. (5) at 50 digits.

    The point (``x``, ``y``, ``z``) is in m, the loop radius ``radius`` in m and the current
    ``current`` in A. On the axis the field is mu0 I a^2 / (2 (a^2 + z^2)^1.5) along z and
    the potential is zero.
    """
    x, y, z, radius, current = (mp.mpf(value) for value in (x, y, z, radius, current))
    rho_m = mp.sqrt(x * x + y * y)
    rho, zbar = rho_m / radius, z / radius
    b0 = MU_0 * current / (8 * mp.pi * radius)
    if rho == 0:
        b_z = MU_0 * current * radius**2 / (2 * (radius**2 + z * z) ** mp.mpf(1.5))
        return [mp.mpf(0), mp.mpf(0), b_z], [mp.mpf(0), mp.mpf(0), mp.mpf(0)]
    denominator = zbar * zbar + (rho + 1) ** 2
    k2 = 4 * rho / denominator
    q2 = (zbar * zbar + (rho - 1) ** 2) / denominator
    k = mp.sqrt(k2)
    big_k, big_e = mp.ellipk(k2), mp.ellipe(k2)
    xi0 = (1 + q2) * big_e - 2 * q2 * big_k
    xi1 = 2 * q2 * big_k - (1 + q2 - k2 / rho) * big_e
    b_rho = b0 * k / mp.sqrt(rho) * zbar / rho / q2 * xi0
    b_z = b0 * k / mp.sqrt(rho) / q2 * xi1
    a_phi = MU_0 * current / (mp.pi * mp.sqrt(denominator)) * ((2 - k2) * big_k - 2 * big_e) / k2
    cos_phi, sin_phi = x / rho_m, y / rho_m
    return (
        [b_rho * cos_phi, b_rho * sin_phi, b_z],
        [-a_phi * sin_phi, a_phi * cos_phi, mp.mpf(0)],
    )


def zero_crossing_rho(zbar: mp.mpf) -> mp.mpf:
    """Return the rho, in loop radii, at which B_z of Eq. (5b) vanishes at height ``zbar``."""

    def axial(rho: mp.mpf) -> mp.mpf:
        """Return the bracket xi_1 of Eq. (5b) at ``rho`` and ``zbar``."""
        denominator = zbar * zbar + (rho + 1) ** 2
        k2 = 4 * rho / denominator
        q2 = (zbar * zbar + (rho - 1) ** 2) / denominator
        return 2 * q2 * mp.ellipk(k2) - (1 + q2 - k2 / rho) * mp.ellipe(k2)

    return mp.findroot(axial, (mp.mpf("0.9"), mp.mpf("1.6")), solver="anderson")


def case(label: str, position: list[float], radius: float, current: float) -> Case:
    """Return a case of the given label, point in m, loop radius in m and current in A."""
    return {"label": label, "position": position, "radius": radius, "current": current}


def off_axis_cases() -> list[Case]:
    """Return the cases of the unit loop at azimuth 0 and 0.7 and of a loop of 0.8 m."""
    cases = [
        case(f"rho={rho!r}, z={zbar!r}, phi=0", [rho, 0.0, zbar], 1.0, 1.0)
        for rho, zbar in UNIT_POINTS
    ]
    for rho, zbar in [(0.5, 0.5), (2.0, -1.0), (0.3, 0.9)]:
        position = [rho * math.cos(0.7), rho * math.sin(0.7), zbar]
        cases.append(case(f"rho={rho:g}, z={zbar:g}, phi=0.7", position, 1.0, 1.0))
    for x, y, z in [
        (0.3, 0.25, 0.0),
        (0.79 * math.cos(0.7), 0.79 * math.sin(0.7), 0.01),
        (1.7, 0.0, -0.4),
    ]:
        cases.append(case(f"a=0.8 m, I=100 A, ({x:.4g}, {y:.4g}, {z:g})", [x, y, z], 0.8, 100.0))
    return cases


def near_wire_cases() -> list[Case]:
    """Return the cases near the wire of the unit loop."""
    cases = []
    for offset in [1e-6, 1e-9, 1e-12]:
        rho = 1.0 - offset
        position = [rho * math.cos(0.7), rho * math.sin(0.7), 0.0]
        cases.append(case(f"near wire rho=1-{offset:g}, z=0, phi=0.7", position, 1.0, 1.0))
    cases.append(case("rho=1.0, z=1e-12, phi=0", [1.0, 0.0, 1e-12], 1.0, 1.0))
    return cases


def axis_and_zero_crossing_cases() -> list[Case]:
    """Return the cases on the axis and just beyond the zero of B_z of the unit loop."""
    cases = [case(f"axis z={zbar:g}", [0.0, 0.0, zbar], 1.0, 1.0) for zbar in [0.0, 0.5, 1e3]]
    for zbar in [mp.mpf("0.5"), mp.mpf("2.0")]:
        rho0 = zero_crossing_rho(zbar)
        for offset in ["1e-4", "1e-7"]:
            rho = float(rho0 + mp.mpf(offset))
            label = f"Bz zero crossing z={float(zbar):g}, rho0={float(rho0):.12g} + {offset}"
            cases.append(case(label, [rho, 0.0, float(zbar)], 1.0, 1.0))
    return cases


def main() -> None:
    """Write the reference field and potential and Eq. (17) as printed at every case."""
    cases = off_axis_cases() + near_wire_cases() + axis_and_zero_crossing_cases()
    for entry in cases:
        field, potential = reference_si(*entry["position"], entry["radius"], entry["current"])
        entry["field_reference"] = [mp.nstr(value, 25) for value in field]
        entry["potential_reference"] = [mp.nstr(value, 25) for value in potential]
        entry["field_printed_eq17_float64"] = printed_eq17_si(
            *entry["position"], entry["radius"], entry["current"]
        )
    OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUTPUT_PATH.open("w", encoding="utf-8") as handle:
        json.dump(cases, handle, indent=1)


if __name__ == "__main__":
    main()
