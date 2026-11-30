# Source sheet: `bremsstrahlung_power` (audit, 2026-11-29)

**CANNOT OPEN** for both cited sources: Stott 2005 is paywalled at IOP, and
nrl.navy.mil turns automated readers away (HTTP 403). Neither 5.35e-3 nor 5.34e-3 was
read in its source. The cfspopcon statement was checked against cfspopcon v9.0.2:
the code matches it, but see the open question under "Checked".

**Read:** `.reference/papers/cfs_2026_cfspopcon_bremsstrahlung.py`, SHA-256
`3ca7a9c94ea62d33d669d1586210472d2ae597422c0b01ca146f8986f8256e98`. It is
cfspopcon tag v9.0.2 (commit 344a6cc), all 66 lines, plus the `stott_feasibility_2005`
entry of the repository's `docs/refs.bib`. No page of Stott 2005 or of the NRL
formulary was read.

**Taken (as printed, where it could be read):**
- Stott 2005, Eq. (13): not read.
- NRL Plasma Formulary 2019, Eq. (30): not read. Neither its coefficient nor its
  equation number nor its section title was seen.
- cfspopcon `bremsstrahlung.py`, lines 33-55. It cites "Formula 13 in
  :cite:`stott_feasibility_2005`" (DOI 10.1088/0741-3335/47/8/011) and computes
  `P_brem = 5.35e-3 * z_effective * Kb` in MW, with
  `Kb = ∫ ne20**2 * sqrt(T_keV) * xrel dV` (density input in 1e19 m^-3 and divided by
  10; T in keV; V in m^3) and
  `xrel = (1 + 2T/Tm) * (1 + (2/z_effective) * (1 - 1/(1 + T/Tm)))`, where
  `Tm = 511.0  # keV, Tm = m_e * c**2`.

**Checked against the source itself** (plain Python, no `bforge`):
- cfspopcon at n_e = 1e20 m^-3, T = 1 keV, Z_eff = 1, without xrel: it gives
  5.35e-3 MW/m^3, the same as BForge. With xrel (1.0078) it gives 5.392e-3.
- cfspopcon xrel at 10 keV, Z_eff = 1: it gives 1.0790, BForge says "8%". Agrees (7.9%).
  Other values: 1.0078 at 1 keV, 1.0393 at 5 keV, 1.1595 at 20 keV, 1.409 at 50 keV
  (Z_eff = 1); 1.0657 at 10 keV with Z_eff = 1.5.
- NRL conversion, done on the coefficient that BForge's test *attributes* to NRL
  (`tests/test_plasma.py:208`: 1.69e-32 N_e T_e^0.5 Σ Z^2 N_Z W/cm^3, with T_e in eV and
  N in cm^-3; not read in NRL): (1e14)^2 · 1000^0.5 · 1.69e-32 W/cm^3 ·
  1e6 cm^3/m^3 = 5.3442e3 W/m^3 = 5.344e-3 MW/m^3. That rounds to BForge's 5.34e-3.
  Stott's 5.35e-3 is 0.108% higher. It implies 1.6918e-32, which lies within the rounding
  of a three-figure 1.69e-32.
- **Open question.** cfspopcon cites Formula 13 for the whole function, xrel included,
  and does not say whether xrel is part of Stott's Eq. (13) or added to it. If Eq. (13)
  prints xrel, BForge cites Eq. (13) for a form with the factor left out, and the
  docstring should say so. This can be settled only from the paper.

**Where the data stop:** not established. Neither cited source was read, so the range of
temperature and charge each gives for its formula is unknown. cfspopcon states no range.
On cfspopcon's factor (Z_eff = 1), the relativistic correction is below 1% only up
to 1.3 keV. It adds 7.9% at 10 keV and 16% at 20 keV.

**What the quantity is:** a power per unit volume. In BForge's units it is MW/m^3, with
n_e in 1e20 m^-3 and T_e in keV. Since 1 MW/m^3 = 1e6 W/m^3, the coefficient is 5.35e3 W/m^3
at n_e = 1e20 m^-3 and k_B T_e = 1 keV = 1.602176634e-16 J. cfspopcon's docstring says "[MW / m^3]", but its decorator returns
MW and its code integrates over volume: that is an inconsistency within cfspopcon. On
the NRL form as BForge states it, the power is per cm^3, so ×1e6 to per m^3. The NRL
form uses Σ Z^2 N_Z, which equals Z_eff n_e by the definition in BForge's docstring.

**The source says:** cfspopcon attributes the coefficient and the formula to Stott 2005,
Formula 13. That attribution was not verified.

**Not checked:**
- Stott 2005, PPCF 47, 1305. `iopscience.iop.org/article/10.1088/0741-3335/47/8/011/pdf`
  returns the abstract page with Purchase and Login prompts and no full text. A search
  found no open preprint. A same-title paper by Stott in Voprosy Atomnoy Nauki i Tekhniki
  (2005, No. 1, pp. 39-43) is a different publication, and its hosts
  (harvester.nas.gov.ua, and nasplib.isofts.kiev.ua by way of dspace.nbuv.gov.ua) serve an
  Anubis anti-bot challenge. It was not read.
- NRL Plasma Formulary 2019.
  `www.nrl.navy.mil/Portals/38/PDF%20Files/NRL_Formulary_2019.pdf` returns
  "Access Denied" (Akamai, HTTP 403). No other route was tried.
- What either source says about its range of validity (non-relativistic, temperature,
  Gaunt factor).
- The maintainer needs to save both PDFs by hand, then check Stott's Eq. (13) for 5.35e-3,
  for its units and for whether it includes xrel, and check NRL's Eq. (30) for
  1.69e-32 and for its equation number in the 2019 edition.
