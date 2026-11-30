# Source sheet: Ortner, Leitner and Slanovc (2023), field of a current loop

After-the-fact audit, 2026-11-29, of what `_elliptic.py`, `loop_magnetic_field`,
`loop_vector_potential` and their tests take from Magnetism 3, 11-31 (2023), DOI
10.3390/magnetism3010002.

**INCONSISTENT.** Eq. (16) (p. 20) and the A.5 docstring (p. 30, line 6) give xi_1 the
opposite sign to Eqs. (5b) (p. 15) and (18) (p. 20), so Eq. (17b) with the printed cel**
is -B_z everywhere: ratio -1 at 12 points, -mu0 I/(2a) at the centre, where (5b), (8),
(9b), A.1, A.2 and Biot-Savart quadrature give +mu0 I/(2a). BForge has the right sign.
All else BForge takes reproduces the paper's own numbers.

**Would change a number** (none calls for a change in BForge)
- Sign: (17b) with A.5 as printed would flip BForge's B_z (factor -1) at every point.
  BForge's -(17b) matches (5b) and the quadrature. Do not act on the print.
- Stopping test: printed `abs(g - k) > g*errtol`, errtol = 1e-6 (A.3 l. 9, 35),
  `fabs(g - qc) >= g*1e-8` (A.4, A.5 l. 18); BForge: 10 passes, no test. A.3's 1e-6 gave
  3.7e-15 in 1 of 5 cases (k_c = 0.9, c = 1, s = 0.3; 2.3e-16 with 1e-8). With A.4's test,
  BForge and print agree to <= 9e-16. At k_c = 4.4e-16, the smallest BForge reaches (nan
  below d = 4 eps a), 8 passes leave 3e-23 at 50 digits, so 10 suffice.
- First step: BForge forms c + s and 2 lambda (s + c k_c) from d1 d2 and d1 + d2 (lambda =
  d2; radial terms / k^4, axial x d2^4), not as A.4, A.5 l. 13-14: same algebra, checked
  term by term. It matches sign-corrected (17) to <= 9e-16 at the points listed by `validation/audits/ortner_2023_checks/check_bforge.py` that lie beyond 0.1 a from the wire, and
  is nearer the exact field where they part: rho = 1 - 1e-9, z = 0: 5.0e-10 vs 1.1e-7; B_z
  1e-7 past its zero at z = 0.5: 9.5e-11 vs 2.6e-9.
- Axis: (17) divides by rho (A.5 l. 13: ZeroDivisionError at rho = 0); BForge gives the
  limit, mu0 I a^2 / (2 (a^2 + z^2)^1.5), to 2.4e-16.

**Citation differences** (no number changes)
- `loop_magnetic_field` cites Eqs. (15)-(17); k^2, q^2, B0 = mu0 I/(8 pi a) are printed with
  Eq. (5) (p. 15), Eq. (14) is used, and the first step is that of A.4, A.5.
- Its note puts the missing sign in (17b). (17b) is right with cel** of Eq. (18); the error
  is in Eq. (16) and the A.5 docstring. Its derivation, (5b) with (14), is correct.
- `loop_vector_potential` cites Eq. (14) and A.4. The paper prints no vector potential;
  only (14) comes from it. Its first step (c + s = 0, 2 d2 (1 - q) = 8 rho/(d1 + d2), passed
  divided by 4 rho) is BForge's own.
- `bulirsch_cel_tail` cites Eq. (13), A.3-A.5: right (pp. 20, 28-29, 29, 30). The docstring
  does not say a fixed count replaces the test, nor that `product` must be >= 0 (A.3 l. 10
  takes abs(k_c)); callers pass d1 d2 >= 0. `tests/test_elliptic.py` states Eq. (13) with
  p = 1 and the state after A.3 l. 27-34 correctly; no test value comes from the paper.
- `validation/papers.md` line 61 lists this file with the same SHA-256. `docs/validation.md`
  has no section on the loop, so the docstrings' precision statement is backed nowhere.

**Read** `.reference/papers/a22d6b22adc5dd5249c49cecf63443616743.pdf`, SHA-256
`4b986b298bb5102a19eb8807b23fbdaf54401e4a615483bd60ffdddd4d14cafb`, journal pp. 11-31
(PDF page + 10). Text of all pages; rendered and read pp. 15, 16, 18, 20-22, 24, 26, 28-30.

**Taken** (rho, z in units of rho0; K, E of parameter m = k^2)
- (5), p. 15: B_rho = B0 (k/sqrt(rho)) (z/rho) (1/q^2) [(1 + q^2) E - 2 q^2 K], B_z =
  B0 (k/sqrt(rho)) (1/q^2) [2 q^2 K - (1 + q^2 - k^2/rho) E], k^2 = 4 rho/(z^2 + (1 +
  rho)^2), q^2 = (z^2 + (1 - rho)^2)/(z^2 + (1 + rho)^2), B0 = mu0 i0/8 pi rho0.
- p. 20: (13) cel = int_0^pi/2 (c cos^2 + s sin^2)/((cos^2 + p sin^2) sqrt(cos^2 + k_c^2
  sin^2)); (14) lambda K(m) + mu E(m) = cel(sqrt(1 - m), 1, lambda + mu, lambda + mu (1 - m));
  (15) xi_0 = cel(q, 1, k^2, -k^2 q^2); (16) xi_1 = cel(q, 1, k^2 (1 - 1/rho), -k^2 q^2
  (1 + 1/rho)); (17a) B_rho = B0 (z/rho) k/(q^2 sqrt(rho)) cel*; (17b) B_z = B0 k/(q^2
  sqrt(rho)) cel**; (18) cel** = (k^2/rho) E - cel*.
- A.3 (pp. 28-29): first step l. 15-17, 27-34; loop l. 36-44; result l. 45 (pi/2)(ss +
  cc em)/(em (em + pp)); A.4, A.5 the same. `bulirsch_cel_tail` is A.3 l. 27-45 with
  p = 1 step for step (mean = em, product = kk, sum = cc, cross = ss, denominator = pp).

**Checked against the source itself** (`python3 -I`, mpmath, no bforge)
- (5) vs Biot-Savart quadrature, 12 points, rho 1e-8 to 1e3, z 0 to 1e4: <= 1e-35. (14):
  50 digits. A.3 vs (13): <= 5.5e-16 (3.7e-15 once). A.4 vs xi_0 of (5a): <= 4.1e-16.
  A.5 vs (16): <= 1.8e-15 (1.3e-11 at rho = 1, z = 1e-3); A.5 / xi_1 of (5b) = -1 at 5
  points; (18) = xi_1 of (5b).
- (17a) vs (5a): <= 5.1e-16 at 12 points; (17b) = -(5b) at all 12. At rho = 1e-3, z =
  0.5: (5b), A.2 `Bz_taylor_k`, quadrature +8.9918 B0; (17b) -8.9918 B0; (8) +100.5 B0 (sign only).
- A.2 vs (5), B0 = 0.05 mT: 4e-17 at k^2 = 4e-6, 1.3e-13 at 0.44; its last B_rho
  coefficients are (9a)'s 3 pi/16 x (1, 1/4, 15/128) x 0.05. Table A1 (p. 28), B_rho rows:
  18 of 18 thresholds within 0.005 of print (order 21, 8 digits: 0.455 vs 0.46).
- Fig. 8a (p. 22): steps read at log10 k^2 = -7.72, -3.25, -1.03, -0.15; A.4's test adds
  a pass at -7.70, -3.25, -1.04, -0.15 (0 to 4 passes, as the text says).
- A.1, SciPy 1.18.1, at (0.01, 100): 1.9e-5 (p. 12: "four correct significant figures").
- BForge (`uv run`, SI, a = 1 and 0.8 m, azimuths 0, 0.7): field <= 5e-16, potential
  <= 6.3e-16 against the 50-digit (5) and Jackson form, at the points listed by `validation/audits/ortner_2023_checks/check_bforge.py` that lie beyond 0.1 a from the wire.

**Where the data stop.** Figs. 3, 5-7: log10(rho/rho0), log10(z/rho0) from -8 to 8, z >= 0,
grid not stated (closest approach to the wire unknown). Fig. 8: k^2 in [1e-12, 1) by the
text, plotted 3e-12 to 0.98 (q = 0.14); its reference is "Stable", whose own error is never
shown. Table A1: k 0.26 to 0.94. No axis point; A.4, A.5 say 0 < k2 < 1. Claimed: "15-16
significant figures", "machine precision everywhere" (pp. 11, 20-22) on all of R^3 but the
loop (Eq. (7)), except B_z at its zero, lost digits ~ log10|B_rho/2B_z| (Eq. (19), p. 21,
"found empirically"). Measured on the print: error ~ eps a/d near the wire (1.1e-7 at
d = 1e-9 a); at its zero B_z loses one digit more than (19), and 4.6e-2 at rho = 1,
z = 1e-9, where (19) gives 5e-9. BForge's "grows as eps a/d" holds (1.1e-10, 3.5e-9,
5.7e-5 at d = 1e-6, 1e-9, 1e-12 a). Its docstrings omit the B_z loss at the zero, which
BForge shares (4.6e-2 at rho = 1, z = 1e-9; vector 5e-10), and where the source holds.

**What the quantity is.** B in units of B0 = mu0 i0/(8 pi rho0): T for i0 in A, rho0 in m,
as BForge's `field_scale`; rho, z, k, q, cel dimensionless. A.1, A.2 return mT with B0 =
0.05 hard-coded ("/20"); the i0, rho0, mu0 behind it are not stated. The current direction
is not stated; m = (0, 0, i0 rho0^2 pi) (p. 17) and the quadrature imply counter-clockwise
from +z, as in BForge.

**The source says** A.3 is Bulirsch's [25] (1969), "taken from Derby2010" [26], "also found
in the first edition of ... Numerical Recipes [31]" ([31] is the 3rd edition, 2007). (14) is
from Fukushima and Ishizaki [28]; A.4, A.5 adapt Fukushima [27]. Python 3.9.9, NumPy 1.21.5,
SciPy 1.7.3 (p. 14). Adopted in Magpylib 4.2.0.

**Not checked.** Jackson Eq. (5.37) (no copy; the docstring's formula matches quadrature of
A to 39 digits). Bulirsch, Derby and Olbert, Fukushima. Colour maps of Figs. 3, 5-7; Table A1
B_z rows; Magpylib; BForge's derivatives. Scripts: `validation/audits/ortner_2023_checks/`
(`check_printed.py`, `check_pass_steps.py`, `check_naive_scipy.py`,
`make_reference_points.py`, `check_bforge.py`), run from the repository root with
`python3 -I`, except `check_naive_scipy.py` (`.venv/bin/python -I`) and `check_bforge.py`
(`uv run python`, after `make_reference_points.py`); they write to
`output/audits/ortner_2023/`. Page images: `.reference/audits/ortner_2023_checks/`.
