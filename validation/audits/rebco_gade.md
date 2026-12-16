# Source sheet: Gade (2019), REBCO critical surface (`rebco_critical_current_density`, `rebco_temperature_margin`)

**INCONSISTENT.** Table 5.2 prints Tc0 = 90 K, but all eight lines of Fig. 5.9 were drawn with Tc0 = 92 K and the other printed constants. With 92 K the fit matches every line to a median of 0.2 to 0.3 px (about 0.2 %). With the printed 90 K, the 77 K and 72 K fits vanish at 6.72 and 11.09 T, while the plotted lines run on to 7.50 T (1.7e7 A/m^2) and 11.44 T (4.0e7 A/m^2). At 65 K and 14.42 T the printed fit gives 2.51e8 A/m^2 against the plotted 4.38e8 (43 % low). A, B_irr0, p, q, alpha and beta as printed do reproduce the lines. BForge uses the printed 90 K.

**Read**
- `.reference/papers/gade_2019_thesis.pdf`, SHA-256 `f086d185679805ec1b6a577617633a90b7fbaf98270fe93a572123e9d43b2468` (as in `validation/papers.md`). Read: printed pp. 16, 31-43, 77-85, 91-94 and the bibliography (PDF pp. 32, 47-59, 93-101, 107-110, 114, 117; PDF page = printed + 16). Eq. (5.18) and Table 5.2 were read from PDF p. 99 rendered at 150 dpi. Fig. 5.9 was read from its embedded raster (PDF p. 100, 2004x1481 px in pure palette colours), Figs. 3.8 and 3.9 from theirs (PDF pp. 55-56). Scripts: `validation/audits/rebco_gade_checks/`, each run from the repository root with `uv run python validation/audits/rebco_gade_checks/<script>.py` (`grid.py` takes the figure, `3.8`, `3.9` or `5.9`). Their module `gade_figures.py` extracts the images into `output/audits/rebco_gade/` with `pdfimages -png -f 100 -l 100` and `-f 55 -l 56`.

**Taken** (all as BForge has them unless said)
- Eq. (5.18), p. 83: J_c(B,T) = (A/B) B_irr(T)^β (B/B_irr(T))^p (1 - B/B_irr(T))^q, B_irr(T) = B_irr0 (1 - T/T_c0)^α. BForge's A B^(p-1) B_irr^(β-p) (1-b)^q is the same expression.
- Table 5.2, p. 83: "Tc0 90 K; Birr0 (Parallel to c plane) 132.5 T; A 1.82962E8 Nm-3T-β; P 0.5875; Q 1.7; Α 1.54121; Β 1.96679" (the last four with no unit). Α and Β are Greek capitals (U+0391, U+0392) that look like Latin A and B. Fig. 5.9 confirms the assignment: with α and β swapped, the fit misses the 4.2 K and 14 K lines by a factor of 8. N m^-3 T^-β = A m^-2 T^(1-β), so with B in T the fit gives A/m^2, which agrees with BForge's unit.
- Sec. 5.3.4.1, p. 80: Eq. (5.12), T_cs = T_c - [I_op / I_c(B0,T0)] (T_c - T0), "the hypothesis of linear dependence of Jc on T". T_cs is defined as the temperature at which I_c = I_op (Fig. 5.8). BForge solves J_c(B, T_cs) = J exactly. It uses that definition, not Eq. (5.12).
- Table 3.3, p. 43 and Table 6.1, p. 94: 13.27 T, 50 kA, Iop/Ic 0.7, 4.5 K, T_cs 16.4 K, margin 11.9 K. Table 5.3, p. 85 and Table 6.1: "Area of REBCO 1.826E-6 m2". Table 3.2, p. 32: "Total superconductor in HTS tapes 1.46" mm^2. All as BForge states. Table 5.3 is the input to a quench run at 13.55 T (p. 84), not at 13.27 T.

**Checked against the source itself**

The Fig. 5.9 axes were calibrated on the gridlines: 75.1 px/T and 280.7 px per decade, so 1 px is 0.82 % in J_c. Each line was separated from the markers of its colour. Median |fit - line|:

| T | line traced | printed 90 K | 92 K | B_irr fitted to the line, and the Tc0 it implies |
|---|---|---|---|---|
| 77 K | 0.11-7.50 T | 55 px; fit zero above 6.72 T | 0.30 px | 8.10 T, 92.0 K |
| 72 K | 0.15-11.44 T | 34 px; fit zero above 11.09 T | 0.21 px | 12.61 T, 92.0 K |
| 65 K | 0.89-14.42 T | 23 px (fit 17 % low) | 0.17 px | 20.03 T, 92.0 K |
| 50 K | 2.66-20.03 T | 11.6 px (9 % low) | 0.19 px | 39.56 T, 92.0 K |
| 33 / 22 / 14 K | to 14.98 / 14.82 / 19.77 T | 3.7 / 1.9 / 1.0 px | 0.23 / 0.21 / 0.24 px | 91.95 / 91.9 / 91.75 K |
| 4.2 K | 0.57-19.77 T | 0.21 px | 0.24 px | not sensitive to Tc0 |

- Fitting Tc0, B_irr0 and α together to the eight B_irr values above gives 91.98 K, 132.37 T and 1.5398, with a largest residual of 1e-4 in ln B_irr.
- Line ends, as plotted / printed fit / fit with 92 K, in A/m^2:
  - 77 K at 7.496 T: 1.74e7 / 0 / 1.71e7.
  - 65 K at 14.42 T: 4.38e8 / 2.51e8 / 4.37e8.
  - 50 K at 20.03 T: 2.56e9 / 2.24e9 / 2.56e9.
  - 4.2 K at 19.77 T: 3.04e10 / 3.03e10 / 3.04e10.
- Against the data markers rather than the lines, the rms error is 0.308 dex with 90 K and 0.057 dex with 92 K. The 90 K fit is zero at the three highest-field points at 72 and 77 K. At the last 65 K and 50 K points the data favour 90 K: the 92 K fit gives 1.56 and 1.26 times the data there, the 90 K fit 0.89 and 1.11 times.
- P. 85 says the "critical temperature Tc which is 70 K even at 13.5 T". The fit gives 69.55 K with 90 K and 71.10 K with 92 K.
- Table 3.3 against the fit at 13.27 T, 4.5 K and 50 kA, solved exactly:
  - 1.826 mm^2: Iop/Ic 0.697, T_cs 16.05 K, margin 11.55 K with 90 K; 0.695, 16.40 K, 11.90 K with 92 K.
  - 1.46 mm^2: 0.872, 9.14 K, 4.64 K with 90 K.
  - Eq. (5.12) with 1.826 mm^2 and T_c(13.27 T) = 69.78 K gives T_cs = 24.3 K.
- Figs. 3.8 and 3.9 against Fig. 5.9:
  - Fig. 3.8 (I_c in kA) is Fig. 5.9's data times a constant 1.900 mm^2: 1.889 to 1.911 over 27 matched points at 4.2-33 K, and 1.86 to 1.95 at 50 K. P. 38 says it used the 1.46 mm^2 of Table 3.2.
  - Fig. 3.8's operating-point star is at 13.66 T and 50.0 kA. Read at 13.27 T, its 4.2 K curve gives 75.7 kA (Iop/Ic 0.66) and its 14 K curve 51.4 kA. The text puts the 50 kA crossing at "approximately 14 K".
  - Fig. 3.9 (caption: "at 13.5 T") lies 4-7 % above Fig. 3.8 at 13.27 T. It gives 78.4 kA at 4.5 K (Iop/Ic 0.64) and crosses 50 kA at 16.2 K, and its star is at 4.2 K. It is not the fit times one area: the area that would make it so runs from 1.79 to 2.01 mm^2 with temperature.

**Where the data stop** (Fig. 5.9 markers: field "parallel to c-axis", normalisation not stated, sample not named)
- 4.2 K: 0.52-20.00 T, 12 points, 3.2e10 to 2.0e11 A/m^2.
- 14 K: 0.14-20.00 T, 13 points.
- 22 K: 0.54-15.02 T, 11 points.
- 33 K: 0.50-14.98 T, 9 points.
- 50 K: about 0.8-20.03 T, at least 22 points, down to 2.0e9 A/m^2.
- 65 K: 0.22-14.41 T, 25 points, down to 2.8e8 A/m^2.
- 72 K: 0.11-11.52 T, 24 points, down to 3.4e7 A/m^2.
- 77 K: 0.20-7.49 T, 16 points, 2.3e7 to 8.6e9 A/m^2.

BForge's stated range and its 92 K statement (11.1 and 6.7 T, against lines to 11.5 and 7.5 T) both agree with these readings. The orientation is printed two ways: Fig. 5.9's axis and caption say "parallel to c-axis", Table 5.2 says "Parallel to c plane". The thesis never says that the c-axis is normal to the tape. "Perpendicular to the tape" is BForge's reading, not something printed.

**What the quantity is.** Fig. 5.9 gives "Critical current density (A/m^2)" against B in T, so the factor to SI is 1. Per which area is not stated. The source's numbers imply the REBCO layer: Table 5.3 gives THEA an "Area of REBCO" beside the fit, and the fit times 1.826 mm^2 gives the 0.7 of Table 3.3. P. 16 says the current flows in a 1-3 µm layer on a 50-120 µm substrate, and the fit's 1.8e11 A/m^2 at 4.2 K and 0.5 T is a value of that scale. Fig. 3.8, however, implies 1.900 mm^2. BForge's "REBCO layer alone" is consistent with the source but not printed in it. BForge's winding-pack fraction of 9e-4 follows from the source's numbers: 384 x 1.826 mm^2 / 0.77 m^2 = 9.1e-4 (7.3e-4 with 1.46 mm^2).

**The source says** (not verified)
- P. 83: the critical surface "is parametrized by fitting equation (5.18) [WBMM00] to the data presented in [Haze11]". [WBMM00] is Wesche, Bruzzone, March, Marinucci and Uglietti, "Thermal stability and quench", HTS4Fusion, Karlsruhe (no year printed). [Haze11] is D. W. Hazelton, "Application of SuperPower 2G HTS Wire to High Field Devices", MT-22, September 2011.
- P. 38: Fig. 3.8 is "plotted on REBCO tape data taken from [Haze10]" (Hazelton, ASC 2010), although its values are Fig. 5.9's data times a constant.
- Pp. 38-39: Iop/Ic = 0.7 comes from Fig. 3.8, and the 11.9 K margin is "estimated" from Fig. 3.9, not from the fit.

**Not checked**
- [Haze10], [Haze11] and [WBMM00]: I did not follow them, as asked. `hazelton_2011_mt22_slides.pdf` is in `.reference/papers/` and was not opened.
- Which Tc0 the thesis's own THEA run used is not printed.
- Whether the exact 16.40 K and 11.90 K agreement with 92 K is a coincidence: the source does not say.
- The figures were read from rasters: Fig. 5.9 to about 0.5 px; the JPEGs of Figs. 3.8 and 3.9 to about 1 px (0.5 kA, 0.04 T, 0.1 K). Marker positions are the centres of their bounding boxes, and the 72 K line's end is hidden under its last marker. I did not run `bforge`.

**Added 2026-12-15.** `rebco_gade_checks/xie_series.py` scales slide 5 of Xie et al. (2009, `xie_2009_mt21_slides.pdf`) to the markers of Fig. 5.9 and compares the printed fit with it beyond them: section 8.5 of `docs/validation.md`. From 14 to 72 K the slide and Fig. 5.9 have the same measurements, within 3%, but for the marker at 14 K and 20 T, which the slide does not have. Those measurements therefore date from 2009 or earlier, where the thesis credits a talk of 2011.

**Added 2026-12-15, with issue 97.** [Haze11], to which the thesis credits its data, was opened for section 8.5 of `docs/validation.md`. Its page 7 has the critical current of three tapes at 4.2 K, which `rebco_gade_checks/hazelton_series.py` reads. None of the three is the 4.2 K series of Fig. 5.9 within 5%: the ratio of the two scatters by −4% to +14% for the undoped tape, the nearest of them.
