"""Appendix A.1 of Ortner et al. (2023) against its stable form.

The sheet is ``validation/audits/ortner_2023.md``. Run it from the repository root with the
SciPy of the project environment::

    .venv/bin/python -I validation/audits/ortner_2023_checks/check_naive_scipy.py

Appendix A.1 (journal pp. 23-24) computes the field from SciPy's ``ellipe`` and ``ellipk``.
The reference is Eq. (17a) with cel* from Appendix A.4, which ``check_printed.py`` confirms
to 2e-16. It prints the SciPy version, the relative error of the radial field of A.1 at
rho = 0.01, z = 100 (in units of the loop radius) and the relative error of the bracket
xi_0 of Eq. (5a) at five small k^2. It takes nothing from ``bforge``.
"""

import math
import sys

import scipy
from scipy.special import ellipe, ellipk


def naive_a1(rho: float, z: float) -> tuple[float, float]:
    """Return B_rho and B_z of Appendix A.1, in mT, at ``rho`` and ``z`` in loop radii.

    The listing's x0, x1 and x2 are named ``denominator``, ``prefactor`` and ``bracket``.
    """
    z_squared = z**2
    denominator = z_squared + (rho + 1) ** 2
    k2 = 4 * rho / denominator
    q2 = (z_squared + (rho - 1) ** 2) / denominator
    k = math.sqrt(k2)
    big_e = ellipe(k2)
    big_k = ellipk(k2)
    prefactor = k / math.sqrt(rho) / q2 / 20
    bracket = (1 + q2) * big_e - 2 * q2 * big_k
    return prefactor * z / rho * bracket, -prefactor * (bracket - k2 / rho * big_e)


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


def stable_br(rho: float, z: float) -> float:
    """Return B_rho of Eq. (17a) with cel* of A.4, in mT, at ``rho`` and ``z`` in loop radii."""
    denominator = z * z + (rho + 1) ** 2
    k2 = 4 * rho / denominator
    q2 = (z * z + (rho - 1) ** 2) / denominator
    return z / rho * math.sqrt(k2) / (q2 * math.sqrt(rho)) * celx_a4(k2, q2) / 20


def main() -> None:
    """Print the error of A.1 at one point and of its bracket xi_0 at five small k^2."""
    sys.stdout.write(f"scipy {scipy.__version__}\n")
    naive = naive_a1(0.01, 100.0)[0]
    stable = stable_br(0.01, 100.0)
    error = abs(naive - stable) / abs(stable)
    sys.stdout.write(
        f"(0.01, 100): naive B_rho {naive!r}, stable {stable!r}, rel err {error:.2e}, "
        f"correct figures ~{-math.log10(error):.1f}\n"
    )
    for k2 in [1e-7, 5e-8, 3.5e-8, 2e-8, 1e-8]:
        q2 = 1.0 - k2
        naive_xi0 = (1 + q2) * ellipe(k2) - 2 * q2 * ellipk(k2)
        stable_xi0 = celx_a4(k2, q2)
        sys.stdout.write(
            f"k2 = {k2:.1e}: naive xi0 rel err {abs(naive_xi0 - stable_xi0) / stable_xi0:.2e}\n"
        )


if __name__ == "__main__":
    main()
