# Source sheet: Bosch and Hale (1992), thermal D-T reactivity (`deuterium_tritium_reactivity`)

**CANNOT OPEN.** The paper (Nucl. Fusion 32, 611) is behind a paywall at IOP, and the IAEA's INIS copy is behind a Cloudflare challenge. I did not read Eqs. (12) to (14) or Table VII, so neither the form nor any constant is confirmed as printed. I did read the authors' 1993 erratum, which reprints Table VIII. With the constants as taken, the formula reproduces all 27 of its D-T rows (0.2 to 50 keV) to the table's four printed figures.

**Read**
- `.reference/papers/bosch_hale_1993_erratum.pdf`, SHA-256 `6cab36994d5aea48ca415f7c703a1f7fc38d67a37e9f4be712574f9eb749d3eb`: H.-S. Bosch and G. M. Hale, Erratum, Nucl. Fusion 33, 1919 (1993), DOI 10.1088/0029-5515/33/12/513, from <https://iopscience.iop.org/article/10.1088/0029-5515/33/12/513/pdf>. I read p. 1919 (PDF page 2) as text and from the page rendered at 150 and 300 dpi. PDF page 1 is IOP's cover sheet, which stamps the download date and IP, so a new download will have a different hash.
- The paper itself: only IOP's article page, which says "This article is corrected by 1993 Nucl. Fusion 33 1919". Its `/pdf` URL returned "not registered by an institution with a subscription to this article". <https://inis.iaea.org/records/4crxt-2ed10> returned HTTP 403, "Just a moment...". I stopped there.

**Taken**
- Form of Eqs. (12) to (14); B_G = 34.3827 keV^1/2; m_r c^2 = 1124656 keV; C1 to C7 from the D-T column of Table VII: **not read**.
- Erratum p. 1919: "TABLE VIII. THERMAL REACTIVITIES FOR ALL REACTIONS AS A FUNCTION OF THE ION TEMPERATURE", with columns T_i (keV) and D(t,n)α (cm^3/s). The erratum says the original 1.3 and 1.8 keV rows held the 1.25 and 1.75 keV values, that this "does not change anything on the fit parameters", and that the table "was shown for comparison with the reader's own calculations".

**Checked against the source itself** (erratum Table VIII, D(t,n)α column, cm^3/s; fit as taken, in plain Python: `validation/audits/bosch_hale_checks/bosch_hale_check.py`, run from the repository root with `uv run python validation/audits/bosch_hale_checks/bosch_hale_check.py`)

| T_i (keV) | 0.2 | 0.5 | 1.0 | 1.3 | 1.8 | 5 | 10 | 12 | 20 | 50 |
|---|---|---|---|---|---|---|---|---|---|---|
| Table VIII | 1.254e-26 | 5.697e-23 | 6.857e-21 | 3.174e-20 | 1.773e-19 | 1.366e-17 | 1.136e-16 | 1.747e-16 | 4.330e-16 | 8.649e-16 |
| fit | 1.253978e-26 | 5.696571e-23 | 6.856884e-21 | 3.174350e-20 | 1.773400e-19 | 1.365783e-17 | 1.136165e-16 | 1.747408e-16 | 4.330202e-16 | 8.649085e-16 |

- All 27 rows round to the printed value. The largest relative difference is 2.3e-4 (12 keV), and every row lies within 0.95 of half a unit in the last place.
- The table cannot confirm every digit (`validation/audits/bosch_hale_checks/bosch_hale_digit_sensitivity.py`, run from the repository root with `uv run python validation/audits/bosch_hale_checks/bosch_hale_digit_sensitivity.py`). A change of ±1 in one digit is caught in every digit of B_G. It is caught only in the leading 5 of 7 digits of m_r c^2, 5 of 6 of C1, C4 and C6, 4 of 6 of C2 and C5, 3 of 6 of C3 and 2 of 6 of C7.
- Independent check (not the source): B_G = π α sqrt(2 m_r c^2), with α = 1/137.036 and the m_r c^2 as taken, gives 34.3827. The CODATA 2018 deuteron and triton rest energies give m_r c^2 = 1124647 keV, 7.7e-6 below the value taken.
- I did not see the uncorrected 1.3 and 1.8 keV rows. The erratum says they held the 1.25 and 1.75 keV values, and the fit lies 24.7 % and 15.2 % above those. This is the table's error, not the fit's.

**Where the data stop.** Table VIII (D-T): 27 Maxwellian ion temperatures from 0.2 to 50 keV. Nothing I read checks the fit above 50 keV. The stated validity range and accuracy of Eqs. (12) to (14) are in the paper, which I did not read: **not established**. So BForge's "valid from 0.2 keV to 100 keV" is unconfirmed above 50 keV. The erratum limits "Equation (16)" to 0.5 to 100 keV ("not for those up to 200 keV"), but I did not see what Eq. (16) is. As taken, 1 − T(C2+…)/(1+…) ≥ 0.826 for all T > 0 (the correction peaks at 0.174 near 14 keV), so θ never diverges.

**What the quantity is.** <σv> is in cm^3/s and T_i in keV (Table VIII header). In SI, multiply by 1e-6 m^3/s and by 1.602176634e-16 J respectively. At 10 keV the table gives 1.136e-22 m^3/s. I did not read the source's definition (per pair of reactants, rate n_D n_T <σv>). The form as taken implies C1 is in cm^3 s^-1 keV, C2 and C3 in keV^-1, C4 and C5 in keV^-2, and C6 and C7 in keV^-3. These units are implied, not read.

**The source says.** The erratum thanks E. Pedretti for the table errors and O. N. Jarvis for the validity limit of Eq. (16). IOP's abstract page, which is not the paper, says the parametrizations are "based on R-matrix calculations". I did not verify either.

**Not checked**
- The paper itself: the form of Eqs. (12) to (14), each Table VII constant and its unit and column label, the original Table VIII, the stated range and accuracy, and the origin of the data. The maintainer would have to save the PDF from IOP with a subscription.
- The constant digits that the table cannot resolve (above), and the fit from 50 to 100 keV.
- Whether Table VIII was computed from the fit or from the R-matrix results. Agreement within rounding at every row suggests the fit, but the erratum does not say. If so, this check confirms the transcription, not the accuracy of the fit.
- BForge's docstring cites the 1992 paper but not the 1993 erratum.
