# Source sheet: Arp, McCarty and Friend (1998), NIST Technical Note 1334 (revised): helium-4 at 0.6 MPa (`rho c_p` of the helium in a quenching cable)

**CONSISTENT.** 0.600 MPa is one of the tabulated isobars (pp. 64-65). Its 35 rows from 3.6 K to 300 K agree with each other, within the rounding of their four printed digits, in seven relations between the columns, among them λ/(ρc_p) against the printed thermal diffusivity. The source has no figure, no worked example and prints no equation of state, so that is what could be checked. Two things are not inconsistencies but bear on the plan: the rows are too far apart to give the peak of ρc_p between 6.5 and 7.0 K point by point, and the NIST WebBook, which rests on another equation of state, differs from them by up to 7% there.

**Would change a number**
1. *Unit.* The table prints the density in kg/m³ and c_p in J/(g K) (heading of p. 64), although p. 23 says "All tabulated values are in SI units". ρc_p in J/(m³ K) is 1000 × DENSITY × Cp. With c_p read as J/(kg K) every value is 1000 times too small.
2. *Which table.* TN 1334 and the WebBook do not give the same numbers at 0.6 MPa. ρc_p of TN 1334 relative to the WebBook is +3.3% at 4.5 K, +0.8% at 5 K, −1.1% at 5.5 K, −0.7% at 6 K, −0.8% at 6.5 K, −7.1% at 7 K, +5.1% at 8 K, +2.0% at 9 K, +0.1% at 10 K, −0.5% at 12 K, within 0.3% from 20 K and within 0.1% from 100 K. In c_p alone: +3.1% at 4.5 K, −7.8% at 7 K, +4.4% at 8 K. In density: within 0.3% up to 6.5 K, +0.8% at 7 K, −0.9% at 10 and 12 K, −0.7% at 20 K, which is more than the average uncertainty either source states (0.15% and 0.25%). The plan has to name the table it takes, and a later comparison with PROCESS depends on which one the PROCESS table follows.
3. *Temperatures.* Between 4 K and 300 K the isobar has 33 rows: 4.2, 4.5, 4.8, 5.0, 5.1, 5.3, 5.5, 6.0, 6.5, 7.0, 8.0, 9.0, 10, 12, 15, 20, 25, 30, 40, 50, 60, 80 K and every 20 K from 100 to 300 K. There is no row at 4.0 K: the next rows down are 3.9 K and 3.6 K. A table that starts at 4.2 K gives nothing for helium at 4.0 K unless the 3.9 K row is included.
4. *Interpolation.* The largest tabulated ρc_p is at 6.5 K (9.871e5 J/(m³ K)) and the largest c_p at 7.0 K (11.37 J/(g K)): the peak of ρc_p lies between two rows.
   - From the source alone: the straight line through the two neighbours misses the row at 6.5 K by −13.7% and the row at 8.0 K by +22.0%, and the trapezoid of c_p from 6.5 to 7.0 K misses the tabulated enthalpy rise by −2.7%.
   - With the WebBook curve in steps of 0.25 K standing in for the shape: sampled at the temperatures of TN 1334 and interpolated linearly it is off by −6.4% at 6.75 K, +11.1% at 7.5 K and +4.5% at 8.5 K. The rows of TN 1334 interpolated linearly are −10.0% at 6.75 K, +9.3% at 7.75 K and +8.5% at 8.5 K from the WebBook.
   - The integral is far less sensitive: ∫ρc_p dT of helium alone from 4.5 to 10 K (not the quench integral) is 3.261e6 J/m³ by the trapezoid over the 12 rows of TN 1334, +0.5% from the WebBook in steps of 0.25 K (3.244e6 J/m³).
   - Above 10 K, linear interpolation in T overshoots the curve, which falls about as 1/T, by up to +3.5% (18 K), +2.0% (70 K) and +1.1% (90 K). Interpolating log(ρc_p) linearly in log T stays within about 0.5% of the WebBook from 14 K to 290 K. It does not help at the peak (−10.3% at 6.75 K).
5. *Pressure.* ρc_p at 0.500 and 0.800 MPa (pp. 62, 66) relative to 0.600 MPa: 1.03 and 0.96 at 4.5 K, 1.24 and 0.83 at 6 K, 0.72 and 1.44 at 8 K, 0.77 and 1.51 at 10 K, 0.83 and 1.36 at 20 K, 0.83 and 1.33 at 50, 100 and 300 K, where it is proportional to p. The isobar the plan names moves the helium term by tens of percent from 6 K up. 0.6 MPa needs no interpolation in pressure.
6. *If the WebBook is taken instead.* Each table it served holds two rows at "600.00" K and 0.006 or 0.00525 MPa between the last row below 5.1953 K and the first above it. They have to be dropped. Its c_p is in J/(g K) too.

**Read** (all fetched on 2026-11-30 and saved in `.reference/papers/`)
- `arp_1998_helium_nist_tn_1334.pdf`, SHA-256 `1532e4c65e1d2bc29da10db9e9ffd57e48ed46070a583bd8019581b44dc81c22`, from <https://nvlpubs.nist.gov/nistpubs/Legacy/TN/nbstechnicalnote1334.pdf>. It is the revised issue: the title page reads "NIST Technical Note 1334 (revised)", "September 1998". A scan of 156 pages, PDF page = printed page + 6. The catalogue page, read through a summarising fetch, dates it 19 February 1998 and showed no link to the PDF. The 1989 issue was not opened.
  - As text (`pdftotext -layout`): pp. iv and 1-11. As images: the title page and pp. iv, 1-3, 18, 20, 23, 34, 62, 64, 65, 66 at 150 dpi, and the rows of pp. 34, 64 and 65 as crops at 300 dpi.
  - The text layer is an optical reading with wrong digits (p. 20: the saturation pressure at 4.950 K as 0.1686 and 0.1866 MPa where the page prints 0.1886 twice). No number below comes from it, except the list of the isobars, the temperature range of the isobars from 120 MPa up and the first temperature of Appendix A.
- `lemmon_2026_webbook_helium_0p6mpa_4_300k.tsv`, SHA-256 `4f8dfeada47facb224dff09018197d5cab355ade0c5397acf4ef010aff6f6617`, from <https://webbook.nist.gov/cgi/fluid.cgi?Action=Data&Wide=on&ID=C7440597&Type=IsoBar&Digits=5&P=0.6&THigh=300&TLow=4&TInc=2&RefState=DEF&TUnit=K&PUnit=MPa&DUnit=kg%2Fm3&HUnit=kJ%2Fkg&WUnit=m%2Fs&VisUnit=uPa*s&STUnit=N%2Fm>.
- `lemmon_2026_webbook_helium_0p6mpa_4_10k.tsv`, SHA-256 `d670505376e79de37fb3f72070eb6dac3f30d6bf41bdf60184311c190a204a81`: the same address with `THigh=10&TLow=4&TInc=0.25`.
- `lemmon_2026_webbook_helium_0p6mpa_4_10k.html`, SHA-256 `7a5c81d3d5f81d61b52043e35e04c1ec35eeda05ade183c58ab9732b12cdf375`: that address with `Action=Load`, the page with the references and notes. It embeds a token that changes, so a new download has another SHA-256.
- Scripts in `validation/audits/nist_helium_checks/`, run from the repository root with `python3 -I`: `render_pages.py` (the page images) and `isobar_checks.py` (plain Python: the rows and every comparison of this sheet, also written to `output/audits/nist_helium/isobar_checks.txt`).

**Taken** (as printed; Appendix B, "PRESSURE = 0.600 [MPa]", p. 64, PDF p. 70; ρc_p computed here as 1000 ρ c_p)

| T (K) | ρ (kg/m³) | c_p (J/(g K)) | ρc_p (J/(m³ K)) | T | ρ | c_p | ρc_p | T | ρ | c_p | ρc_p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 3.600 | 148.8 | 2.779 | 4.135e5 | 8.000 | 52.91 | 9.249 | 4.894e5 | 100.0 | 2.863 | 5.201 | 1.489e4 |
| 3.900 | 146.1 | 3.098 | 4.526e5 | 9.000 | 41.12 | 7.757 | 3.190e5 | 120.0 | 2.389 | 5.197 | 1.242e4 |
| 4.200 | 143.1 | 3.415 | 4.887e5 | 10.00 | 34.24 | 6.980 | 2.390e5 | 140.0 | 2.050 | 5.196 | 1.065e4 |
| 4.500 | 139.6 | 3.757 | 5.245e5 | 12.00 | 26.27 | 6.253 | 1.643e5 | 160.0 | 1.795 | 5.194 | 9323 |
| 4.800 | 135.7 | 4.152 | 5.634e5 | 15.00 | 19.91 | 5.813 | 1.157e5 | 180.0 | 1.597 | 5.194 | 8295 |
| 5.000 | 132.7 | 4.464 | 5.924e5 | 20.00 | 14.45 | 5.526 | 7.985e4 | 200.0 | 1.438 | 5.193 | 7468 |
| 5.100 | 131.2 | 4.639 | 6.086e5 | 25.00 | 11.44 | 5.401 | 6.179e4 | 220.0 | 1.308 | 5.193 | 6792 |
| 5.300 | 127.8 | 5.040 | 6.441e5 | 30.00 | 9.491 | 5.335 | 5.063e4 | 240.0 | 1.199 | 5.193 | 6226 |
| 5.500 | 124.0 | 5.529 | 6.856e5 | 40.00 | 7.109 | 5.269 | 3.746e4 | 260.0 | 1.107 | 5.193 | 5749 |
| 6.000 | 112.2 | 7.386 | 8.287e5 | 50.00 | 5.693 | 5.239 | 2.983e4 | 280.0 | 1.029 | 5.193 | 5344 |
| 6.500 | 95.65 | 10.32 | 9.871e5 | 60.00 | 4.751 | 5.223 | 2.481e4 | 300.0 | 0.9602 | 5.193 | 4986 |
| 7.000 | 76.99 | 11.37 | 8.754e5 | 80.00 | 3.572 | 5.207 | 1.860e4 |  |  |  |  |

- Isobars (headings of Appendix B): 0.010, 0.020, 0.040, 0.060, 0.080, 0.101325, 0.120 to 0.200 in steps of 0.020, 0.210, 0.230, 0.240, 0.260, 0.280, 0.300, 0.350, 0.400, 0.500, **0.600**, 0.800, 1.000 to 3.000 in steps of 0.200, then up to 2000 MPa. The columns of p. 64 are T, ρ, PV/RT, u, h, s, c_v, c_p and the speed of sound. Those of p. 65 are (T/V)(∂V/∂T)_p, (V/c_v)(∂P/∂T)_V, (P/ρ)(∂ρ/∂P)_T, the dielectric constant minus 1, λ, η, λ/(ρc_p) and the Prandtl number.
- p. 1: "The molar mass of helium-4, M, was approximated as 4.0026 g/mol". Table 1: critical point P_c = 227 460 Pa, T_c = 5.1953 K, ρ_c = 69.64 kg/m³. The WebBook page has 5.1953 K, 0.22832 MPa and 69.58 kg/m³.
- Uncertainty of the density, Table 2, p. 3, average and maximum: 0.15% and 1.5% (0.8-20 K, 0.2-100 MPa, "Except in critical region"), 0.25% and 0.75% (20-70 K, 0-2 MPa), 0.1% and 0.5% (printed "70-50" K, evidently 70-150 K, 0-10 MPa), 0.1% and 0.25% (150-400 K, 0-10 MPa). Critical region, "T_c ± 5%, ρ_c ± 20%": 3.0% and 8.0%. The 0.6 MPa isobar has ρ within 20% of ρ_c only from 6.8 to 7.9 K, where T is not within 5% of T_c. c_p has no figure of its own: "the derived properties will be less accurate, typically by an order of magnitude, than the densities" (p. 3).

**Checked against the source itself** (`isobar_checks.py`)
- 35 rows, 3.6 to 300 K, each column computed from the others against the printed one. Largest difference in units of what the rounding allows: PV/RT = pM/(ρRT) 0.92, h = u + p/ρ 0.76, λ/(ρc_p) against THDIFF 0.66, c_p − c_v = pE²/(ρTK) 0.63, Grüneisen 0.75, speed of sound 0.64, Prandtl 0.67. No row is outside. At 6.5 K: THDIFF printed 0.2142E-07, λ/(ρc_p) = 2.142e-8 m²/s; c_p − c_v of the printed columns 7.585, pE²/(ρTK) = 7.584 J/(g K).
- Enthalpy rise between rows against the trapezoid of c_p: within rounding from 3.6 to 5.5 K and from 20 to 300 K. From 5.5 to 20 K it is off by +0.5% to +1.2% (rounding 0.06% to 0.3%), and by −2.7% for 6.5-7.0 K and −0.5% for 7-8 K. That is the spacing of the rows, not a contradiction: a cubic through four rows brings 9-20 K to 0.3%, and the WebBook's own c_p and h give −3.6% for 6.5-7.0 K. From 4.2 to 300 K: 1563.2 J/g tabulated, 1563.8 J/g by the trapezoid.
- Ideal gas at 100, 200, 300 K: c_p 5.201, 5.193, 5.193 against 5R/(2M) = 5.1932 J/(g K) (+0.15%, 0.00%, 0.00%). ρ 2.863, 1.438, 0.9602 against pM/(RT) = 2.8884, 1.4442, 0.9628 kg/m³ (−0.88%, −0.43%, −0.27%), which implies a second virial coefficient of 12.4 ± 0.3, 12.0 ± 1.0 and 11.3 ± 0.2 cm³/mol. ρc_p against 5p/(2T) = 15000, 7500, 5000 J/(m³ K): −0.73%, −0.43%, −0.27%. The WebBook's ρ and c_p there are within 0.05% of TN 1334.
- The same state twice: Appendix A (p. 18) interpolated between 4.200 and 4.250 K to the boiling point of Table 1, 4.2221 K, against the rows L and V of the 0.101325 MPa isobar (p. 34). Pressure 0.10134 against 0.101325 MPa; ρ 125.0 against 124.9 and 16.85 against 16.84 kg/m³; c_p 5.258 against 5.255 and 9.147 against 9.144 J/(g K); h 10.02 and 30.74 J/g in both.
- The source contradicts itself only outside the numbers: "70-50" in Table 2, "SI units" on p. 23 over columns in J/g, and "[McCarty and Arp, 1989]", "[Arp, 1989]" on p. 1 for works its bibliography dates 1990.

**Where the data stop**
- The 0.600 MPa isobar has 65 rows from 0.8000 K to 1500 K. λ, η, the diffusivity and the Prandtl number are printed from 3.6 K up only ("validity is unknown below 3.5 K", p. 4).
- Below 4.2 K at 0.6 MPa the table is compressed liquid: ρ rises from 143.1 kg/m³ at 4.2 K to 156.2 kg/m³ at 2.1-2.2 K, c_p falls from 3.415 to its smallest value, 1.922 J/(g K) at 2.7 K, and then rises to the lambda line at 2.115 K (rows marked 3: 12.44 at 2.114 K, 7.438 at 2.116 K). Below it is He II, down to 0.02041 J/(g K) at 0.8 K. There are no saturation rows (0.6 MPa is above P_c) and no melting row. The 2.700 K row lies between T_A = 2.45 K and T_M = 2.90 K of p. 2, where the table averages two state equations and is "not exactly consistent". Rows from 3.0 K up come from the He I equation alone.
- The isobars run from 0.010 to 2000 MPa. Those from 120 MPa up have rows from 80 to 300 K only. Stated validity: 0.8 to 1500 K to 100 MPa, and to 2000 MPa between 75 and 300 K "at reduced accuracy" (p. 1). Appendix A (saturation) runs from 0.8 to 5.100 K.

**What the quantity is.** c_p is the specific heat at constant pressure per mass, in J/(g K): × 1000 gives J/(kg K). ρ is in kg/m³. ρc_p = 1000 ρ c_p in J/(m³ K) is per volume of helium at the density it has at T on the isobar, which falls from 139.6 kg/m³ at 4.5 K to 0.9602 kg/m³ at 300 K. It is not per volume of conductor. The source prints no ρc_p. Its THDIFF column is λ/(ρc_p), and λ/THDIFF agrees with the product within 0.07% in every row. Temperatures are "consistent with the ITS-90 temperature scale ... to within appropriate uncertainties" (p. 1). The source prints no gas constant: the checks use the CODATA 2022 value.

**The source says** (not verified)
- The tables are "calculated from a computer program" built on two state equations "joined smoothly": He I, McCarty and Arp, Adv. Cryog. Eng. 35, 1465 (1990), "valid from about 2.5 to 1500 K with pressures to 100 MPa", and He II with the lambda line, Arp, J. Low Temp. Phys. 79, 93 (1990), 0.8 to 2.5 K. The equations "will not be repeated here" (p. 2). The source names no measurement of density or specific heat.
- p. iv: this is "a second printing of Technical Note 1334, 1989" with "several minor revisions": the viscosity above 300 K, the dielectric constant and the surface tension. It names no change to ρ or c_p.
- λ is from Hands and Arp, Cryogenics 21, 697 (1981), fitted to the 1972 code and not refitted (p. 4).
- The WebBook page says its equation of state is Ortiz-Vega, Hall, Holste, Arp, Harvey and Lemmon, "final equation of state, to be submitted to J. Phys. Chem. Ref. Data, 2018", with an uncertainty of 0.25% in density below 50 K up to 10 MPa and "about 2%" in heat capacities, "higher" in the critical region.

**Not checked**
- The two state-equation papers and the WebBook's: none was opened, so no row was recomputed from an equation, and which table is nearer the truth at the peak is not known.
- The 1989 issue (NASA CR-186992): whether its 0.6 MPa rows are those of 1998.
- An independent second virial coefficient: none was opened. Only what the two tables imply is given.
- The c_p of the 0.500 and 0.800 MPa rows was read at 150 dpi and has no second column to check it. Their densities pass PV/RT. Pages 63 and 67 were not read.
- The rows of the 0.6 MPa isobar below 2.0 K and above 300 K, and every other isobar.
- `quench.py` of PROCESS was not opened and the quench integral was not evaluated, as instructed.
