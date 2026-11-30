# Source sheet: Kovari et al. (2016), Part 2, the journal version

Second audit, 2026-11-29, by the `source-auditor` agent, of everything BForge takes from
M. Kovari et al., Fusion Eng. Des. 104, 9-20 (2016), DOI 10.1016/j.fusengdes.2016.01.007.
The first audit, on the arXiv preprint, is `nb3sn.md`. Section 7.1 and Table 3 (p. 16)
and Table 6 (p. 19) were read again outside the audit, in the journal PDF.

**CONSISTENT.** Eqs. (10)-(17) with the TF column of Table 1 (p. 11) reproduce the
journal's own Fig. 3 (p. 11) at 40 points within 0.42 A, one pixel of its raster. Every
Nb3Sn item BForge takes is printed in the journal with the numbers of the preprint. One
finding against BForge, outside Nb3Sn, in Table 3.

**Read**
- Journal: `.reference/papers/kovari_2016_process_engineering.pdf`, SHA-256
  `c4d2f2779b2a277541b9c242af60b96901eb8deb238de59fa0a1b4f57c66ab54`. Pages 9 and 11
  (rendered at 150 and 300 dpi, Fig. 3 JPEG extracted), 15 and 16 (rendered), text of
  pp. 10, 12, 19 and 20.
- Preprint: `.reference/papers/kovari_2016_process_engineering_arxiv.pdf`, SHA-256
  `b10463e71ddf76b0d7b6c65c5c7b65273bae221b2936bf412dad6e4066400893`. Pp. 4, 5 and 13
  rendered, text of pp. 3, 11, 19 and the references.

**Would change a number**
- Table 3 (p. 16), caption: "secondary cycle thermal efficiency, defined as gross
  electric power divided by thermal power deposited in the secondary coolant. f =
  fraction of heat to the divertor." Water, divertor heat used: 31%; not used: n.a.
  Helium, used: 0.411 - 0.339f; not used: 41.1%. BForge applies the efficiency to all of
  the heat, the divertor's included, which is the "used" case. 0.411 on all of the heat
  overstates the gross power by 0.411/(0.411 - 0.339f) - 1: 4.3% at f = 0.05, 9.0% at
  f = 0.10, 15.5% at f = 0.163 (Table 6, p. 19: 338 of 2073 MW to the divertor). No code,
  test or preset uses 0.411.
- Section 7.1 (p. 16): the pumping power "through each of the first wall, breeder zone,
  divertor, and shield" is a user fraction "of the thermal power deposited in the coolant
  from the reactor"; defaults 0.0005 (water) and 0.085 (helium); the separation "allows a
  different coolant to be assumed for each system". BForge applies one fraction to all of
  the heat: exact for one coolant, or with the heat-weighted mean fraction.
- Nb3Sn: none.

**Citation differences.** None in numbering: Eqs. (10)-(17), Table 1 and Fig. 3 on p. 11;
Sec. 7.1 and Table 3 on p. 16, as the preprint and BForge have them. Volume, first page,
year and DOI match p. 9. The journal title puts PROCESS in quotation marks.

**Taken (journal p. 11, identical in the preprint p. 4)**
- Eq. (10) I_C = (C/B) s(eps)(1 - t^1.52)(1 - t^2) b^p (1 - b)^q, with I_C the "Critical
  strand current in the reference strand (0.82 mm diameter, copper: non-copper ratio =
  1)". Eq. (11) T_C*(B, eps) = T_C0max [s(eps)]^(1/3) (1 - b0)^(1/1.52). Eq. (12)
  B*_C2(T, eps) = B_C20max s(eps)(1 - t^1.52). Eq. (13) s(eps). Eq. (14) eps_sh =
  C_a2 eps_0,a / sqrt(C_a1^2 - C_a2^2). Eqs. (15)-(17) b, b0, t.
- Table 1, TF column: C = 16,500 "(AT)", B_C20max = 32.97, T_C0max = 16.06, p = 0.63,
  q = 2.1, C_a1 = 44, C_a2 = 4, eps_0,a = 0.00256. Only C carries a unit.
- The division of I_C by the non-copper area is not printed (Eq. (18): J_c^sup "is
  derived from the reference strand described above").

**Checked against the source itself.** Fig. 3, "Strain = -0.3%", 3 to 7 K, 10 to 16 T,
read on the journal's JPEG against the equation, at 10.02 T and 15.97 T: 3 K 283.7/284.0
and 104.9/105.1 A; 4 K 255.0/255.2 and 86.8/87.0 A; 5 K 222.0/222.1 and 67.2/67.3 A;
6 K 185.6/185.8 and 47.3/47.4 A; 7 K 147.3/147.4 and 28.6/28.6 A. Largest difference over
40 points 0.42 A, one pixel. Ticks at 12 and 14 T at 395 and 637 px against 395.3 and
637.2 predicted. -0.25% or -0.35% would miss by 4-8 A, 0% by 15-31 A. The test hand
calculation (12 T, 4.2 K, -0.25%) gives I_c = 185.8992 A and J = 7.040278e8 A/m^2.

**Journal vs preprint.** Identical in substance: Sec. 2.2, Eqs. (10)-(19), Table 1, Fig. 3
(curves agree within 0.45 A at 35 points), the introduction of Sec. 7, Sec. 7.1, Tables 2,
3, 6 and 7, references [3], [4], [6] and [7]. Only typography differs.

**Not checked.** No source outside the two PDFs. No worked number of the simple model
tests the pumping defaults or Table 3 (the DEMO A pumping power, 14 MW, is 0.68% of the
heat and matches neither default). Whether Table 3's gross power is net of the secondary
pumps is not stated. Journal pp. 13, 14, 17 and 18 and the supplementary data unread.
