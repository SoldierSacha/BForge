# Source sheet: Hanson and Hirshman, Phys. Plasmas 9, 4410 (2002), DOI 10.1063/1.1507589

CONSISTENT: Eqs. (4), (7), (8) and (9) agree with each other, with the integrals they come from and with Fig. 2. BForge rewrites Eqs. (7) and (8) exactly and reproduces them, at 60 digits, to 4e-16 or better at the points listed below, and to of order eps L/s at a distance s beside the segment. One aside is a factor of about 5 off: where Eq. (4) fails, "about 10^-7". BForge does not use it.

**Would change a number:** None. These all match: the prefactor mu0 I/(4 pi), the factor 2 in B, the absence of a factor 2 in A, the sign e x R_i, R_i, R_f, L and the units. Three things BForge adds that the paper does not print:
- (a) nan within a few rounding errors of the coordinates from a segment, where Eq. (8) is still finite: s < 9e-16 m beside a 2 m segment centred on the origin, and s < 1.5e-12 m beside one centred 1000 m from it. At s = 3e-16 m, Eq. (8) gives 6.7e8 T. The paper says only "a simple test on eps". (`validation/audits/hanson_hirshman_2002_checks/nan_band.py`, `uv run python`.)
- (b) A segment of zero length gives 0, which is the limit as L -> 0.
- (c) The value of MU_0 (CODATA 2022).

**Read:** `.reference/papers/hanson_hirshman_2002_filament_segment.pdf`, SHA-256 `a78c50ab1e981f44afbd27fbd84c4e74f1731727ee34c2cc18ebecaef78c2fcd`.
- PDF pp. 1-4: p. 1 is the publisher's cover; journal pp. 4410-4412 are PDF pp. 2-4.
- Pp. 4410-4411 were also read as images, at 150 and 300 dpi.

**Taken:**
- Symbols (p. 4410):
  - L = |x_f - x_i|
  - e = (x_f - x_i)/L
  - R_i(f) = x - x_i(f), from the end point to the field point, with length R_i(f)
- Eq. (7), p. 4411: A = (mu0 I/4 pi) e ln[(R_i + R_f + L)/(R_i + R_f - L)] = (mu0 I/4 pi) e f(eps), with f = ln[(1+eps)/(1-eps)] and eps = L/(R_i + R_f).
- Eq. (8), p. 4411: B = (mu0 I/4 pi) e x R_i [2L(R_i + R_f)/(R_i R_f)] / [(R_i + R_f)^2 - L^2].
- Eq. (9), p. 4411: B = (mu0 I/4 pi) R_i x R_f (R_i + R_f)/[R_i R_f (R_i R_f + R_i . R_f)]. The paper gives it as "the expression of Ref. 2".
- No numeric constant and no unit is printed.
- The code uses three exact identities: (R_i + R_f)^2 - L^2 = R_i R_f |u_i + u_f|^2; L e x R_i = R_i (L x u_i); and A = e log1p(2L/(R_i + R_f - L)).
- Citations:
  - Neither docstring gives an equation number: Eq. (7) for A, Eqs. (8)-(9) for B.
  - The B docstring rewrites Eq. (9). The paper credits Eq. (9) to its own Ref. 2 (Anderson et al., UCRL-52029, 1976), not to itself.
  - The tests attribute nothing to this paper.

**Checked against the source itself** (`validation/audits/hanson_hirshman_2002_checks/`, each run from the repository root):
- At 60 digits, at 4 points (`validation/audits/hanson_hirshman_2002_checks/printed_equations.py`, run with `python3 -I`, Python 3.11), each to 1e-37 or better:
  - Eq. (4) = Eq. (7), and Eq. (8) = Eq. (9) and to its own first line
  - Eqs. (3), (5), (6) and (10)
  - curl of Eq. (7) = Eq. (8)
- f' = 2/(1 - eps^2) agrees to the 15 digits printed.
- Simpson's rule on Eq. (2) and on the Biot-Savart integral matches Eqs. (7) and (8) to 5e-15.
- Griffiths Eq. 5.37 at s = 0.4 m gives 3.849483558212835e-7 T, as does Eq. (8).
- Wire of half-length 1e4 m: B/(mu0 I/2 pi s) - 1 = -5.000e-9 = -(s/H)^2/2. A(0.02 m) - A(0.07 m) = (mu0 I/2 pi) ln 3.5.
- On the forward extension:
  - Eq. (4) is exactly 0/0, as the text says.
  - Eq. (7) = ln(1 + L/alpha).
  - Eq. (8) = 0.
- On the segment, eps = 1, and eps equals the eccentricity c/a.
- Fig. 2, p. 4411: I digitized 253 dots (`validation/audits/hanson_hirshman_2002_checks/digitize_fig2.py`, run with `uv run python`; it renders the page at 300 dpi with `pdftoppm` into `output/audits/hanson_hirshman_2002/`). They give a slope of -2.01 in log10(err) against log10(y), and log10(err) = -11.29 at y = 1e-2.
  - Eq. (4) in IEEE double gives -1.99 and -11.10, with medians within 0.36 decade from y = 1e-7 to 1e-2.
  - Eq. (7) at the same points is within 4.5e-16, as in "accurate to near machine precision".
- The text says Eq. (4) fails below "about 10^-7 (square root of the machine epsilon)". In double, sqrt(eps) = 1.5e-8.
  - Eq. (4) returns 0 at y = 3e-8 to 5e-8 and divides by zero at y = 2e-8 or less.
  - At 1e-7, the left end of the plot, Eq. (4) is still finite.
- BForge against Eqs. (7) and (8) at 60 digits, for the same double inputs (`validation/audits/hanson_hirshman_2002_checks/bforge_against_printed.py`, run with `uv run python`):
  - 4e-16 or better at generic points, at the Fig. 2 points, up to 1e25 m away and on both extensions.
  - Beside a slanted 2 m segment, s = 1e-2 to 1e-15 m: B within 0.04 to 0.23 of eps L/s, as the docstring says; A within 1.3e-3.
  - The docstring examples: 2e-16.
- Eqs. (7) and (8) evaluated as printed, in double (`validation/audits/hanson_hirshman_2002_checks/bforge_vs_printed_in_double.py`, run with `uv run python`):
  - Off by 6.9e-4 and 2.4e-2 at 1e-7 m beside a 2 m segment, and divide by zero at 1e-8 m.
  - Eq. (7) is off by 2.2e-5 at 1e12 m and gives 0 at 1e17 m.
  - BForge is within 3e-16 at all of these points.

**Where the data stop:** There are no measured data.
- Eqs. (7) and (8) hold for every x off the segment, end points included (p. 4411).
- Fig. 2 has one series:
  - y = 1e-7 to 1e-2, at x = (sqrt 5, y, 0); the dots span 10^-6.95 to 10^-2.00
  - a segment from 0 to 1 on the x axis
  - the relative error of |A| from Eq. (4), against a reference the paper does not name

**What the quantity is:** A and B of one segment carrying a current I. The paper writes Eq. (1) with J dx'. The SI form mu0/4 pi is used, with no units printed. With mu0 in H/m and lengths in m, A is in T m and B in T, a factor of 1 to SI.

**The source says:**
- Eq. (1) is from Jackson, 3rd ed., p. 181.
- Eq. (9) is Ref. 2 "in our notation", singular only on the segment.
- Refs. 1-4 are singular on the extension of the segment, and Ref. 8 on the bisecting plane.
- NESCOIL uses Eq. (8).
- Fig. 2 was computed by the authors; they do not state the precision.

**Not checked:**
- None of Refs. 1-10 was opened. That Fig. 2 was computed in double is my inference.
- In McGreivy et al. only Eq. (1) was read; it matches. Their convergence claim was not checked.
- The docstring's eps r/a far from a closed coil was measured on one square loop only, at 0.4 to 0.9 of eps r/a.
