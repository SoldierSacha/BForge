# Source sheet: Takayasu, Minervini and Bromberg (2010), torsional strain of a twisted tape (`tape_torsional_strain`)

**CONSISTENT.** Eq. (5) with θ = 2π/L_p, together with Eqs. (13) and (14) and w = 4.05 mm, reproduces the analytical line of Fig. 3a from 76 to 1000 mm of twist pitch, within the width of the line. BForge's ω²w²/12 is Eq. (7) and matches to rounding. The source does not take everything it prints into its figures: Eq. (15) (BSCCO, not used by BForge) as printed does not give the Fig. 4a line, and one inequality on p. 339 has a typo.

**Would change a number:** None. Eq. (5) and Eq. (7) of the source, its θ (twist angle per length, rad/m), its full width w, its zero-net-force assumption and its x measured from the centre line are all as BForge has them. A caller who starts from a twist pitch must use ω = 2π/L_p. That is the reading that reproduces Fig. 3a. With π/L_p the strain is 4 times smaller. The source never prints the conversion. BForge takes no pitch, so no BForge number changes.

**Read**
- `.reference/papers/takayasu_2010_torsion_strain.pdf`, SHA-256 `00a3b2e19cf97aaf38dae7a53cf04ce74b165aa55303be9718775f487ee26647` (as in `validation/papers.md`). This is a cover page plus journal pp. 337-344, and all 9 PDF pages were read (PDF page = journal page - 335). I used `pdftotext -layout` and also rendered every page at 150 dpi. Eqs. (1)-(5), (9)-(15) were cropped at 300 dpi. Figs. 3a and 4a were read from their embedded rasters (`pdfimages -png`, PDF pp. 7-8, 933x648 and 1040x753 px), which `digitize_fig3a.py` and `digitize_fig4a.py` extract into `output/audits/takayasu_2010/` as `fig3a-000.png` and `fig4a-000.png`.
- `.reference/papers/paz_soldan_2020_winding_angle.pdf` (SHA-256 `c5f1c15a...a390225`), p. 3: Eq. (2) and ref. 19, rendered at 200 dpi.
- Scripts in `validation/audits/takayasu_2010_checks/`, run from the repository root: `fig3a_model.py`, `fig4a_model.py` (plain Python with NumPy), `digitize_fig3a.py` and `digitize_fig4a.py` (with Pillow), all with `python3 -I`, and `bforge_check.py` (run with `uv run python`).

**Taken** (as printed)
- p. 338, Eq. (1): AB₂ = √(L² + (xφ)²) ≈ L{1 + ½(xφ/L)²}. Eq. (2): ε_t = ½(xφ/L)² = x²θ²/2, "where θ is the twist angle per unit length (θ = φ/L)". x is the distance from the z-axis, the centre line of the tape, which has width w and thickness t (Fig. 1a, p. 339).
- p. 338, Eqs. (3)-(4): zero net longitudinal force ("the tape does not have net force in the longitudinal direction") gives ε_o = −θ²w²/24.
- p. 339, Eq. (5): ε_x = ε_t + ε_o = (θ²/2)(x² − w²/12). Eq. (7): ε_max = w²θ²/12 "at the far ends (x=±w/2)". Eq. (8): ε_min = −w²θ²/24 at x = 0.
- p. 340, Eq. (12): a tape at offset h from the twist axis, perpendicular to its face (stacked or lapped), has the same ε_x as in Eq. (5).
- BForge has ½ω²(x² − w²/12) and ω²w²/12 (`src/bforge/tape.py`, `torsional_strain = twist_rate² · width² / 12`), which are Eqs. (5) and (7) with θ → ω. Paz-Soldan's Eq. (2), ½(Δθ_wind/ΔL)²(x² − w²/12), cites this paper (ref. 19) and restates Eq. (5) term by term. Citation: BForge's [2] names no equation. The equation is Eq. (5) and the edge value is Eq. (7), both on p. 339, with θ defined on p. 338.

**Checked against the source itself**
- Eqs. (3)-(8) (`fig3a_model.py`): the mean of Eq. (5) over the width is 0 (−7e-14). Eq. (5) at x = w/2 and at x = 0 equals Eqs. (7) and (8) to rounding. The zero of Eq. (5) is |x| = w/(2√3). P. 339 prints the compressive region as "−w(2√3) < x < w(2√3)", with the "/" missing. The tensile region on the same line is printed correctly.
- Fig. 3a (YBCO, w = 4.05 mm). Pitch at which the line, as plotted, crosses each level, against Eqs. (5)+(13)+(14) with θ = 2π/L_p and 40-point Gauss quadrature as the source used:
  - 0.96 (bottom of the axis, where the line is clipped): 76-77 vs 76.4 mm.
  - 0.97: 80 vs 80.9 mm.
  - 0.98: 89 vs 88.0 mm.
  - 0.99: 102-105 vs 102.2 mm.
  - At 120 / 150 / 200 / 300 mm: 0.9951 / 0.9981 / 0.9994 / 0.9999 vs 0.9950 / 0.9980 / 0.9994 / 0.9999.
  - The line ends at 998 mm at 1.000, against 1.00000.
  - The line is about 10 px thick (13 mm in pitch on the steep part). With θ = π/L_p the model would cross 0.99 at 51 mm and give 0.9994 at 100 mm, against 0.989 plotted.
- Fig. 4a (BSCCO, w = 3.05 mm, θ = 2π/L_p). Eq. (15) as printed, p. 343, does not join up: it gives 1 at ε = 0⁻ and 0.202 at 0⁺, then 0.043 at 0.004⁻ and 4.95 at 0.004⁺. That contradicts the "5% degradation at 0.4% strain" printed under it, and it gives 0.58-0.66 along a line plotted at 0.95-1.00.
  - Reconstruction (my inference, not printed): a middle branch exp(−12.8ε), which gives 0.950 at 0.004, and a top branch continuous with it.
  - With it, the model matches the line within 0.001 from 99 to 1004 mm: 0.952 / 0.971 / 0.988 / 0.996 / 1.000 at 99 / 128 / 200 / 344 / 1004 mm, against 0.952 / 0.971 / 0.988 / 0.996 / 0.9995.
  - The top branch is not exercised: the edge strain stays ≤ 0.0036.
- BForge (`bforge_check.py`). A planar circle of R = 1 m with rotation θR sin φ gives ω = θ at φ = 0. For both tapes at L_p = 75-1000 mm (e.g. 6.8125e-3 for YBCO at 89 mm, 3.0604e-3 for BSCCO at 100 mm), BForge equals Eq. (7) to 1e-15 relative.

**Where the data stop**
- No strain was measured. Eq. (5) is tested only through I_c, at 77 K with no applied field and a criterion of 100 µV/m, on straight tapes 300 mm long that were twisted about their own centre line.
- YBCO, SuperPower SCS4050, w = 4.05 mm, t = 0.128 mm, I_c0 = 86.5 A (Fig. 3a):
  - Pitch 89 mm to about 973 mm as plotted. The text says 1000 mm. That is θ = 6.5-70.6 rad/m, θw ≤ 0.29 and an Eq. (7) edge strain ≤ 6.8e-3.
  - I_c/I_c0 runs from 0.968 to 1.008.
  - At 89 mm the data are 0.968-0.969 against the model's 0.981.
  - Above 150 mm the data lie up to 0.7% above the model. The source says this is residual strain release, which the model does not include.
- BSCCO-2223, AMSC, w = 3.05 mm, t = 0.249 mm, I_c0 = 69.4 and 67.4 A (Fig. 4a):
  - Pitch about 100 to 1040 mm, I_c/I_c0 0.79-1.00.
  - The data leave the model below 200 mm and the damage is permanent. The source says this comes from plastic yielding, which the model leaves out.
- The model holds for:
  - a straight, thin rectangular tape;
  - θw/2 ≪ 1 (Eq. (1));
  - elastic behaviour, with no net longitudinal force;
  - the shear strain γ_max = θt omitted, which is 0.9% for YBCO at 89 mm.
- What the source does not treat: curved tapes, combined bending, and a tape offset along its width from the twist axis. The `tape_torsional_strain` docstring gives no sentence on the range in which the source holds, which CLAUDE.md asks for.

**What the quantity is.** ε is a dimensionless longitudinal strain, and the fits of Eqs. (14)-(15) take it as a fraction, not %. θ is an angle per length. The source prints no unit for it and gives pitch in mm. The fits reproduce Fig. 3a with θ = 2π/(L_p · 1e-3 m) rad/m. w and x are in the same length unit, 1/θ.

**The source says** (not verified)
- Eq. (2) is "obtained as [1]", Maguire et al., IEEE TAS 17, 2034 (2007).
- Zero net force: [9] Timoshenko, Strength of Materials II p. 288, and [10] Green, Proc. R. Soc. A 154, 430 (1936). γ_max = θt: [11] Timoshenko, Theory of Elasticity p. 308.
- YBCO I_c(ε), Eq. (14): from SuperPower's web site, "measured by Danko van der Laan, NIST" [13]. BSCCO Eq. (15): [14] ten Haken et al., IEEE Trans. Mag. 32, 2720 (1996), chosen to give the manufacturer's 5% at 0.4%.
- The torsion tests are the authors' own, at MIT PSFC. The BSCCO samples are those of the LDX coil [12].
- P. 344 cites "[5, 14]" for Gd/Zr REBCO, but [14] is the BSCCO paper, and [15] is never cited.

**Not checked:** the cited works above. Against which frame Paz-Soldan measures θ_wind. The relation of twist pitch to counter angle in the test, which the source does not give.
