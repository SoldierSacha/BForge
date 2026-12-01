# Source sheet: Guritanu et al. (2004), specific heat of Nb3Sn (heat capacity of the superconductor in the quench balance)

**CONSISTENT.** The printed normal-state fit C_n = γT + β₃T³ + β₅T⁵, with the printed γ, β₃ and β₅, reproduces the C/T and S/T of the paper's own Figs. 2b and 3 from 0.2 to 22 K within 1.6 %, and the printed Θ_D(0), Θ_D(200 K), X-ray density and atomic volume follow from the other printed numbers. The fit is stated for T < 22 K only. From 22 to 200 K the paper prints no table and no fitted representation, and above 200 K it has nothing.

**Would change a number:**
- **Between 22 and 200 K the specific heat can only be read off a figure.** The paper prints no table of C(T), and it does not fit the phonon spectrum with Einstein modes: no modes or weights are printed. It prints the fit below 22 K and two Debye temperatures, Θ_D(0) = 234 K and Θ_D(200 K) ≅ 350 K. Fig. 2a is a one-bit raster of 603 × 460 px: one pixel is 0.42 K and 0.072 J/(K gat) (0.73 J/(kg K)), and the curve is 3 to 6 px thick.
- **The printed fit must not be used above 22 K.** It is 16 % below Fig. 2a at 30 K and 57 % below at 40 K. Its lattice term peaks at 34.4 K, and C_n is negative above 45.4 K.
- **The constants of PROCESS are not this paper's.** Per kg, with the printed 99.5 g per gram-atom: γ = 0.1377 J/(kg K²) against PROCESS's 0.1, β₃ = 1.528e-3 J/(kg K⁴) against 0.001 (which is Θ_D = 269 K), and β₅ = −7.74e-7 J/(kg K⁶), which PROCESS lacks. PROCESS's c_300 = 210 J/(kg K) is 0.838 of 3R, below what the paper measures at 200 K already (224 J/(kg K), 0.895 of 3R). The same form with the paper's γ, β₃ and 3R is 10 to 37 % above Fig. 2a from 20 to 200 K: the form needs fitted constants, and the paper prints none.
- **PROCESS's form against the paper.** The paper's value is the printed fit at 20 K and a reading of Fig. 2a elsewhere. A bracket is the full thickness of the plotted curve.

  | T (K) | paper, J/(K gat) | paper, J/(kg K) | PROCESS, J/(kg K) | PROCESS / paper | × 8040 / 8910 |
  |---|---|---|---|---|---|
  | 20 | 1.244 (Fig. 2a: 1.26 [1.08, 1.52]) | 12.5 | 9.55 | 0.76 | 0.69 |
  | 30 | 3.14 [2.89, 3.40] | 31.6 | 26.25 | 0.83 [0.77, 0.90] | 0.75 |
  | 50 | 8.04 [7.80, 8.31] | 80.8 | 80.29 | 0.99 [0.96, 1.02] | 0.90 |
  | 77 | 13.73 [13.51, 13.95] | 138.0 | 144.59 | 1.05 [1.03, 1.07] | 0.95 |
  | 100 | 16.93 [16.76, 17.12] | 170.2 | 173.85 | 1.02 [1.01, 1.03] | 0.92 |
  | 150 | 20.62 [20.52, 20.74] | 207.2 | 197.75 | 0.95 [0.95, 0.96] | 0.86 |
  | 200 | 22.32 [22.18, 22.47] | 224.3 | 204.64 | 0.91 [0.91, 0.92] | 0.82 |

  Per kg, PROCESS is within 5 % of the paper from 50 to 150 K, 9 % low at 200 K and 17 to 24 % low at 20 and 30 K. At 77 and 100 K it is above the paper, which per kg is not the conservative side.
- **Density.** The paper prints an X-ray density of 8.91 g/cm³ (p. 4), 10.8 % above PROCESS's 8040 kg/m³. With each one's own density, the heat capacity per volume of PROCESS is 0.69 to 0.95 of the paper's (last column).
- **Per gram-atom, not per mole of Nb3Sn.** "one gat is ¼ of a mol, i.e. 99.5 g of Nb3Sn" (p. 3), so 1 J/(K gat) = 10.05 J/(kg K). Read per mole, a constant would come out 4 times too small per kg.
- **The electronic term is not γT at high temperature.** For Θ_D(200 K) the paper subtracts γT/3 above 0.3 Θ_D (p. 6). At 200 K the Debye function for 350 K plus γT/3 gives 22.42 J/(K gat), against 22.32 in Fig. 2a. With γT it gives 24.25, which is 8.6 % above the figure.
- **The normal state below about 10 K was not measured.** There the fit is an extrapolation, constrained by the entropy at T_c(H) (p. 6).

**Read**
- `.reference/papers/guritanu_2004_nb3sn_specific_heat.pdf`, fetched on 2026-11-30 from <https://arxiv.org/pdf/cond-mat/0403590>, SHA-256 `6f09e3b8bad988e8e1916f115ce0fc76bdd65775b270deff194a30e929865805`. It is arXiv:cond-mat/0403590v2 of 17 June 2004, which the abstract page gives as the last revision: a manuscript of 28 pages. I added no row to `validation/papers.md`.
- All 28 pages as text (`pdftotext -layout`), and pp. 3 to 7, 17 and 22 as renders. The embedded rasters of pp. 21 to 25 (Figs. 1, 2a, 2b, 3 and 4) were read by their pixels. Figs. 5 and 6 (pp. 26 to 28) were not examined.
- `.reference/PROCESS/process/models/tfcoil/quench.py`, lines 240 to 283, and `process/core/constants.py`, line 328, at commit ab6f6ab7.
- Scripts in `validation/audits/guritanu_2004_checks/`, run from the repository root as `python3 -I <script>`: `printed_constants.py` (plain Python), `fig2a_total_specific_heat.py`, `fig2b_fig3_fig4_normal_state.py`, `fig1_inset_cell_volume.py` (NumPy and Pillow) and `render_pages.py`. They write into `output/audits/guritanu_2004/`.

**Taken** (as printed, all per gram-atom; no equation is numbered)
- p. 6: "We assume that for T < 22 K, the normal-state specific heat obeys the usual form C_n(T) = γT + β₃T³ + β₅T⁵".
- p. 7: γ = 13.7 mJ/(K² gat), β₃ = 0.152 mJ/(K⁴ gat) and β₅ = −0.077 µJ/(K⁶ gat), from "a global fit of all S_n(T) curves between T_c(H) and 22 K" with S_n(T) = γT + β₃T³/3 + β₅T⁵/5. Θ_D(0) = (12Rπ⁴/(5β₃))^(1/3) = 234 K.
- p. 6: the effective Debye temperature "increases monotonously from Θ_D(0) = 234 K (see below) and Θ_D(T = 200 K) ≅ 350 K", after subtracting C_e = γT up to T ≈ 0.2 Θ_D and "an electronic specific heat reduced by a factor of 1 + λ ≈ 3" above T ≈ 0.3 Θ_D. "Anharmonic corrections are neglected."
- Table I, p. 17: T_c = 17.8 ± 0.1 K, a = 5.293 ± 0.001 Å at room temperature, V_gat = 11.085 ± 0.005 cm³/gat at 10 K, γ = 13.7 ± 0.2 mJ K⁻² gat⁻¹, Θ_D(0) = 233.7 ± 2 K.
- p. 4: a polycrystal made by hot isostatic pressing of Nb and Sn powders, nominal Nb0.746Sn0.254, 1100 °C for 24 h under 100 bar of argon. Its "macroscopic density is greater than 98.3% of the X-ray density of 8.91 g/cm³". p. 5: the midpoint of the specific-heat jump is at 17.75 K.
- The only molar mass is the 99.5 g of p. 3. No specific heat is given per kg or per volume.

**Checked against the source itself** (C/T and S/T in mJ/(K² gat))
- Θ_D(0): the printed β₃ gives 233.8 K. Printed: 234 K (p. 7) and 233.7 ± 2 K (Table I).
- Fig. 2b, dashed "normal-state extrapolation", seven dashes from 0.2 to 4.3 K: 13.9 to 16.7 read, against γ + β₃T² + β₅T⁴ = 13.7 to 16.5, each within one pixel (0.28).
- Fig. 2b, normal-state data. In a field, at 14, 15, 16.5, 17 and 17.5 K: 40.8, 43.8, 49.5, 51.5, 53.0 read, against 40.5, 44.0, 49.4, 51.2, 53.0. In zero field above T_c, the lowest normal-state points: within 0.5 % from 18.5 to 21 K (20 K: 62.1 against 62.2), and 0.8, 1.0 and 1.5 % above the fit at 21.5, 22.0 and 22.3 K.
- Fig. 3, full line, T² = 10 to 80 K²: within 0.07 (0.5 %) of γ + β₃T²/3 + β₅T⁴/5. Zero-field data, T² = 320 to 495 K²: 0.2 to 0.7 % above it.
- Fig. 4, plateau of C_e/T in the normal state: 13.3 to 13.7 from T² = 180 to 400 K², against γ = 13.7, rising to 14.2 at 495 K².
- Jump: the zero-field curve of Fig. 2b peaks at 86.8 and drops between 17.72 and 17.87 K. Less C_n/T = 53.9 that is 32.8, against the printed 34 at 17.75 K.
- Fig. 2a against the fit: 1.26 [1.08, 1.52] at 20 K and 1.54 [1.30, 1.73] at 22 K, against 1.244 and 1.523 J/(K gat). Fig. 2b times T gives 1.242 and 1.538.
- Fig. 2a at 200 K: 22.32 [22.18, 22.47] J/(K gat), against 3R f_D(350/200) + γT/3 = 21.51 + 0.91 = 22.42. The reading inverts to Θ_D = 356 K. The effective Θ_D of the readings rises monotonically, as the paper says: 250, 262 and 284 K at 20, 30 and 50 K (with γT), and 301, 326 and 356 K at 100, 150 and 200 K (with γT/3).
- Dulong-Petit: 3R = 24.94 J/(K gat) = 250.7 J/(kg K). Fig. 2a at 200 K is 0.895 of it, and its lattice part 0.86. The paper does not mention the limit.
- Density: a = 5.293 Å with 8 atoms per cell gives 11.163 cm³/gat, so 8910 kg/m³ for Nb0.746Sn0.254 (99.46 g/gat) and 8901 kg/m³ for Nb3Sn (99.36 g/gat). Printed: 8.91 g/cm³. The printed 99.5 g fits the sample's composition and is 0.14 % above Nb3Sn.
- V_gat: the first markers of the inset of Fig. 1, at 10 K, are a = 5.2854 Å and c = 5.2716 Å, so a²c N_A/8 = 11.085 cm³/gat. Printed: 11.085 ± 0.005.
- Two disagreements change nothing taken. The circle labelled "293 K" in the inset of Fig. 1 is drawn at 5.2945 Å, on the corner of the frame, against the printed 5.293 ± 0.001 Å (0.09 % in volume). The caption of Fig. 2 gives a demagnetization factor of 0.05 on pp. 15 and 23 and of 0.03 on p. 22.

**Where the data stop**
- Zero field, 15 to 200 K: an adiabatic continuous-heating calorimeter, a 0.30 g piece, about 3000 points, scatter about 0.02 % (p. 5 and the caption of Fig. 2). The curve of Fig. 2a runs to the right frame, which is 200 K. Nothing is said or plotted above 200 K, and no room-temperature specific heat is given.
- Up to 22 K: a relaxation calorimeter, a 21 mg piece of the same sample (p. 6), in zero field from 1.2 K and in 2, 4, 7, 10, 13 and 16 T from 1.5 K. The data of Fig. 2b run to its frame at 22.4 K.
- Normal state: measured above 17.75 K in zero field, and down to about 10 K at 16 T ("can suppress superconductivity in Nb3Sn only down to ~10 K").
- One sample: a binary bulk polycrystal, of which 30 to 40 % transforms martensitically at 40 to 45 K. There "No singularity was observed" in C within the scatter. The paper says nothing about wires, strain or additions.
- A quench calculation to 150 K can take the printed fit below 22 K and, from 22 to 150 K, only readings of Fig. 2a. One to 250 K finds nothing above 200 K. Keeping Θ_D = 350 K and γT/3 up to 300 K would give 248 J/(kg K) there: that is my arithmetic, not the paper's.

**What the quantity is.** The total specific heat C in J K⁻¹ gat⁻¹ (Fig. 2a), and C/T, S/T and C_e/T in J or mJ K⁻² gat⁻¹. A gram-atom is a quarter of a mole of Nb3Sn, 99.5 g as printed. To SI: 1 J/(K gat) = 10.05 J/(kg K) = 8.95e4 J/(m³ K) with the X-ray density of 8910 kg/m³ at room temperature, or 9.02e4 J/(m³ K) with V_gat at 10 K. The paper does not say whether C is at constant pressure: it is the heat capacity of a sample as measured in a calorimeter.

**The source says** (not verified)
- The data are new and the authors' own. The sample was made at Forschungszentrum Karlsruhe and is characterized in its ref. [20], Goldacker et al., IEEE Trans. Appl. Supercond. 3, 1322 (1993). The calorimeters are those of ref. [28], Junod (1996). The paper names no laboratory or date for the calorimetry.
- 1 + λ ≈ 3 is from refs. [29], Grimvall, and [30], Freericks et al., Phys. Rev. B 65, 224510 (2002).
- Earlier values: γ = 13.1 [31], 11.2 to 13.5 [15], 8.3 [18] and 11 [19] mJ/(K² gat), and Θ_D(0) = 228, 225 to 238, 230 and 232 K.
- Knapp, Bader and Fisk (1976), which PROCESS cites, is not among its 55 references.

**Not checked**
- The journal version, Phys. Rev. B 70, 184526, was not opened: whether it changes a constant or adds a table is unknown. A text search of v1 finds the same γ, β₃, β₅, Θ_D, density and lattice parameter.
- The references above, and the EFDA and ITER documents and the paper of Knapp et al. that PROCESS cites. `constants.py` gives no source for 8040 kg/m³.
- The atomic weights of Nb and Sn (92.906 and 118.71) were written from memory.
- The readings of Fig. 2a are not the authors' data: they carry the thickness of the plotted curve, given in brackets, and about 0.3 K on the temperature axis.
- The quench integral was not evaluated and `stellarator/coils/quench.py` was not opened, as instructed. No other source for the specific heat of Nb3Sn was compared.
