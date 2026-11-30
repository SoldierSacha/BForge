# Source sheet: ISS04 (Yamada et al. 2005) and the Sudo limit (Sudo et al. 1990)

**CANNOT OPEN**, both papers. IOP served its subscription page. Only the publisher's abstracts were read: they print BForge's constants, and the Sudo abstract's own beta limit can be re-derived from its density limit. Nothing in the body of either paper was read.

**Read** (2026-11-29; the files are in `.reference/papers/`)
- `yamada_2005_abstract/iop_article_page.html` `16617569a02d1c5657edc25ab5cf0081c7dead1fcfc0188a35c58c2c1b4bf2a0`, from <https://iopscience.iop.org/article/10.1088/0029-5515/45/12/024/pdf>. Its formula is `iss04_formula.gif` `31cd6f093dfdbbb7f96a2c01180d9405b2f8116122fe6b667d5e84fea360404f`, from <https://content.cld.iop.org/journals/0029-5515/45/12/024/revision1/nf193796in002.gif>.
- `sudo_1990_abstract/iop_article_page.html` `402f5ecf82380ca6b2f46bf91f05076f74da1a4eee39cd5e39cf1b639fb3e0fa`, from <https://iopscience.iop.org/article/10.1088/0029-5515/30/1/002/pdf>. Its formulas are from `…/0029-5515/30/1/002/revision1/nf_30_1_002inline{1,2,5}.gif`: `confinement_formula.gif` `6ad3b856f10000a966300ccf4d7144c0cd45f75a5e8ffbb36c82190cedc620b3`, `density_limit_formula.gif` `200494f587e94e4341d7bbb44f9eedd5a966fab87614a8430e631ce112063658` and `beta_limit_formula.gif` `4674e7773994a476ec0302343040d5318ce73daa1958604d9e3282e829c66367`.
- `lion_2021_process_stellarator.pdf` (hash as in `papers.md`), PDF pp. 5–6 rendered, 16, 18 and 22. The PDF page is the journal page plus 1. `lion_2025_stellaris.pdf`, p. 32 rendered.
- PROCESS `ab6f6ab7`: `models/physics/confinement_time.py` lines 159–195 and 3349–3398, and `models/stellarator/density_limits.py` lines 14–111.

**Taken**
- Yamada, abstract: τ_E^ISS04 = 0.134 a^2.28 R^0.64 P^-0.61 n̄_e^0.54 B^0.84 ι_2/3^0.41. It has no units and no equation number.
- Lion 2021, Eq. (9), journal p. 4, prints n̄_e^**0.52** (read on the rendered page) and no units. Lion 2025, Eq. (A.7), p. 32, prints n_19^0.54. PROCESS has 0.54, with n̄ in 1e19 m^-3 and P "Net Heating power [MW]".
- Sudo, abstract: n_c^S (10^20 m^-3) = 0.25 P^0.5 B^0.5 a^-1 R^-0.5. It also prints τ_E^S (s) = 0.17 P^-0.58 n^0.69 B^0.84 a^2.0 R^0.75 and β_c^S (%) = 0.55 P^0.77 B^-0.82 a^-0.69 R^-0.60.
- Lion 2021, Eq. (20), journal p. 5: the same formula, with no units for P, B, a or R. PROCESS computes `0.25e20*sqrt(P*B/(R*a**2))`, labelled "line-averaged", then multiplies it by ⟨n⟩_V/n̄.

**Checked against the source itself**
- Yamada: nothing. The abstract gives no number to evaluate the formula at.
- Sudo abstract: β_c^S, which the abstract says it derived from τ_E^S and n_c^S. Put n = n_c^S into τ_E^S and assume W = Pτ_E = 1.5⟨p⟩V, V = 2π²Ra² and β = 2μ₀⟨p⟩/B². The abstract states none of these assumptions. The result has exponents P 0.765, B −0.815, a −0.690 and R −0.595, against the printed 0.77, −0.82, −0.69 and −0.60, and a prefactor of 0.554 against the printed 0.55. The n_c prefactor enters as c^0.69: a printed 0.545 to 0.555 allows c = 0.244 to 0.250, while 0.20 or 0.30 would give 0.48 or 0.63. The script is `validation/audits/iss04_sudo_checks/sudo_beta_check.py`, run from the repository root with `uv run python validation/audits/iss04_sudo_checks/sudo_beta_check.py`.
- Lion 2025, a secondary source: its (A.8) prints n_19^-0.18. From (A.7) with 0.54 this is −0.179; with 0.52 it would be −0.231. The other exponents agree to rounding (`validation/audits/iss04_sudo_checks/a8_check.py`, run from the repository root with `uv run python validation/audits/iss04_sudo_checks/a8_check.py`). Lion 2021 prints no τ_E, no P and no ratio n/n_sudo, so its numbers cannot show which exponent it used.

**Where the data stop:** not read. The Yamada abstract mentions "more than 3000 data points from nine major stellarator experiments". The Sudo abstract names Heliotron E, W VII-A, L2 and Heliotron DR, heated by ECH and/or NBI. Neither gives ranges. Nothing I read supports BForge's "small and medium-sized".

**What the quantity is**
- ISS04: τ_E is in s, a unit printed only in PROCESS. n̄_e is line-averaged (Lion 2021, PROCESS), in 1e19 m^-3 only by Lion 2025 and PROCESS. P is in MW only by PROCESS. Lion 2021 calls P "combined effective plasma heating", and its Eq. (7) counts bremsstrahlung, line and synchrotron radiation, not "core" radiation. Core-only is PROCESS's `i_rad_loss = 1`, so BForge's "as in [2]" is not quite Lion's wording. B is "toroidal magnetic field" (Lion 2021, PROCESS). ι_2/3 is "at s = 2/3" with s "a flux surface coordinate" in Lion 2021, where BForge says two thirds of the minor radius. If s is the normalised flux, the surface lies at 0.82a.
- Sudo: n_c is in 10^20 m^-3, factor 1e20. The abstract defines P as "the absorbed power (MW)", n as "line average electron density", B "on the plasma axis", a as the "average minor radius" and R, all after τ_E^S. That n_c is a line average is implied by β_c, not stated.
- **Mismatch:** `stellarator_plant` gives `sudo_density_limit` the transport loss (`iss04_loss_power`), while the abstract and the docstring say absorbed power. PROCESS does the same, so the −0.25% in `docs/validation.md` §1 does not test it. With 475.0 MW of transport and 132.9 MW of core radiation (§1), absorbed power raises the limit by ×1.13.

**The source says** (not verified): ISS04 is ISS95 renormalised by "a confinement enhancement factor" (Yamada abstract). The Sudo limit is "obtainable under the optimum condition" (Sudo abstract). Lion 2021, p. 5, says the limit "accounts for excessive impurity radiation at high edge densities" and that "equation (20) was exceeded in W7-X and LHD experiments [28, 29]", citing Miyazawa et al., Nucl. Fusion 48, 015003 (2008) and Fuchert et al., Nucl. Fusion 60, 036020 (2020).

**Not checked:** the bodies of both papers. Other copies turned automated readers away: core.ac.uk 72808531 (Cloudflare), pure.mpg.de `Yamada.pdf` (Anubis) and the IAEA FEC 2004 proceedings (Cloudflare). NIFS-651 is a different paper. Not in scope: `iss04_loss_power` cites Lion 2025 Eq. (A.8), which is τ_E(T), not P = (W/C)^(1/0.39). I audited the docstrings at HEAD `c3d2987`.
