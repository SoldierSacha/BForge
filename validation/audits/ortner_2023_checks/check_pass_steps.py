"""Passes of the stopping test of Ortner et al. (2023).

The sheet is ``validation/audits/ortner_2023.md``. Run it from the repository root with the
standard library alone::

    python3 -I validation/audits/ortner_2023_checks/check_pass_steps.py

It prints each k^2 at which the stopping test of Appendix A.4 (journal p. 29), transcribed
verbatim, adds a pass, to compare with the steps of Figure 8a (journal p. 22). It takes
nothing from ``bforge``.
"""

import math
import sys

# Intervals of k^2, each holding one step of the pass count.
INTERVALS = [(1e-9, 1e-7), (1e-4, 1e-2), (0.05, 0.2), (0.5, 0.9), (0.9, 0.999999)]


def passes_a4(k2: float) -> int:
    """Return the passes that the loop of Appendix A.4 takes at the parameter ``k2`` = k^2.

    The loop is the listing of A.4 with q^2 = 1 - k^2, and its names are those of the
    listing.
    """
    q2 = 1.0 - k2
    qc = math.sqrt(q2)
    p = 1 + qc
    g = 1
    cc = k2 * k2
    ss = 2 * cc * (qc / (qc + 1))
    em = p
    kk = qc
    count = 0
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
        count += 1
    return count


def transition(low: float, high: float) -> float:
    """Return the k^2 between ``low`` and ``high`` at which the pass count steps.

    A geometric bisection of 200 halvings keeps ``high`` on the side that takes as many
    passes as ``high`` does.
    """
    target = passes_a4(high)
    for _ in range(200):
        middle = math.sqrt(low * high)
        if passes_a4(middle) == target:
            high = middle
        else:
            low = middle
    return high


def main() -> None:
    """Print each step of the pass count of A.4 with the k^2 at which it happens."""
    for low, high in INTERVALS:
        k2 = transition(low, high)
        sys.stdout.write(
            f"{passes_a4(low)} -> {passes_a4(k2)} passes at k^2 = {k2:.3g} "
            f"(log10 {math.log10(k2):.2f})\n"
        )


if __name__ == "__main__":
    main()
