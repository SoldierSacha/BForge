# Sources that were read

The papers, theses and slides that the code and `docs/validation.md` rest on are kept
in `.reference/papers/`, which git ignores: they are not ours to distribute. This table
says what each file is, where it came from and the SHA-256 of the copy that was read, so
that a later session can find the same file or fetch it again.

- Look here before fetching a source, and read the copy in `.reference/papers/`.
- Add a row when you read a new source, with the SHA-256 of the file
  (`shasum -a 256`).
- `pdftotext -layout` gives the text of a PDF. A figure or a table is read from the
  page rendered with `pdftoppm -r 150 -f <page> -l <page> -png`.
- The repositories of the University of Southampton and of CERN (`eprints.soton.ac.uk`,
  `cds.cern.ch`) turn automated readers away. The maintainer saves a file from there.

| File | Source | Fetched from | SHA-256 |
|---|---|---|---|
| `gade_2019_thesis.pdf` | P. V. Gade, "Conceptual design of high temperature superconducting toroidal field coils for future fusion power plants", dissertation, KIT (2019), DOI 10.5445/IR/1000098163 | <https://publikationen.bibliothek.kit.edu/1000098163/40478638> | `f086d185679805ec1b6a577617633a90b7fbaf98270fe93a572123e9d43b2468` |
| `paz_soldan_2020.pdf` | C. Paz-Soldan, J. Plasma Phys. 86, 815860501 (2020), arXiv:2003.02154 | <https://arxiv.org/pdf/2003.02154> | `c5f1c15aaad009237cd73090865057e066cbaf9b21ce2b2657c12a080a390225` |
| `senatore_2016.pdf` | C. Senatore et al., Supercond. Sci. Technol. 29, 014002 (2016), arXiv:1512.01930 | <https://arxiv.org/pdf/1512.01930> | `7ad34fc68efe87d0199399e15cdd063a8089db12940f663559f045df28f84895` |
| `senatore_2024.pdf` | C. Senatore, M. Bonura and T. Bagni, Supercond. Sci. Technol. 37, 115013 (2024), DOI 10.1088/1361-6668/ad7f95 | <https://iopscience.iop.org/article/10.1088/1361-6668/ad7f95/pdf> | `47da2d4c5bd64237447bd7f35dfa328a52d976f975a351f6803fa5c81afe862c` |
| `johnson_2011_fft_differentiation.pdf` | S. G. Johnson, "Notes on FFT-based differentiation", MIT (2011) | <https://math.mit.edu/~stevenj/fft-deriv.pdf> | `b460d033a7ae2be979c3e8c6249c0be26cf5faa81f8dae0f2294ac55717ded95` |
| `succi_2024_seminar_slides.pdf` | G. Succi, "Elaboration and experimental verification of a scaling law for REBCO coated conductors based on the physics of pinning", seminar, CERN, 18 April 2024 | <https://indico.cern.ch/event/1271361/> | `29bdfa06e2bc95d16e140e2d403ce50fa9569f192a300f4ab4591592e49b5760` |
| `hazelton_2011_mt22_slides.pdf` | D. W. Hazelton, "Application of SuperPower 2G HTS wire to high field devices", MT-22, Marseille, 13 September 2011 | <https://web.archive.org/web/20170429223523/http://superpower-inc.com/system/files/2011_0913+MT22+2CO-3+Hazelton.pdf> | `04bee3d20b2c5717fc0641a31c7a8f64cdc84798ac9d66f51bb3233c0866bb0d` |
| `xie_2009_mt21_slides.pdf` | Y. Y. Xie et al., "Second-generation HTS wire for magnet applications", MT-21, Hefei, October 2009 | <https://web.archive.org/web/20170429001334/http://superpower-inc.com/system/files/2009_1021+MT21_2G+for+coil_SP_YYXie.pdf> | `5db29a71d68079287c92f833038b5c1e2f3357a1d2f55d5ccd8ab652dbb20f6c` |
| `lion_2025_stellaris.pdf` | J. Lion et al., Fusion Eng. Des. 214, 114868 (2025), DOI 10.1016/j.fusengdes.2025.114868 | <https://publikationen.bibliothek.kit.edu/1000179851/172386752> | `7fd72c1242ce3a17a9c4b9a4597fcb9ff5296b942b2d8343a0b463539d8d3865` |
| `lion_2021_process_stellarator.pdf` | J. Lion et al., Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf | <https://doi.org/10.1088/1741-4326/ac2dbf> | `de35f398fc6f3068c61f3ae59094f9a9302aef96bfe13cc7c2bc005713c45d2e` |
| `hurwitz_2023_self_force.pdf` | S. Hurwitz, M. Landreman and T. M. Antonsen, arXiv:2310.09313 (2023) | <https://arxiv.org/pdf/2310.09313> | `0cbbaba8480b3aae874e8b7a97ae054e888749b161a509ccf239c522d79d68f8` |
| `landreman_2023_rectangular_conductor.pdf` | M. Landreman, S. Hurwitz and T. M. Antonsen, arXiv:2310.12087 (2023) | <https://arxiv.org/pdf/2310.12087> | `cabe925e8713df5a0a39e3817d366e7b1beb64da35e23be9ae31c1a761e98a3e` |
| `bottura_2009_iter2008.pdf` | L. Bottura and B. Bordini, "J_C(B, T, ε) parameterization for the ITER Nb3Sn production", IEEE Trans. Appl. Supercond. 19, 1521 (2009), DOI 10.1109/TASC.2009.2018278, the typeset copy on the first author's page | <https://botturl.web.cern.ch/Lu/papers/IEEETAS19_1521-1524_2009.pdf> | `96adf378eeccdc8c503dcf18cac6106fd452c4f9c317129ad6929de66d5572d7` |
| `kovari_2016_process_engineering_arxiv.pdf` | M. Kovari et al., "PROCESS: a systems code for fusion power plants - Part 2: Engineering", Fusion Eng. Des. 104, 9 (2016), DOI 10.1016/j.fusengdes.2016.01.007, the preprint arXiv:1601.06147v1 | <https://arxiv.org/pdf/1601.06147> | `b10463e71ddf76b0d7b6c65c5c7b65273bae221b2936bf412dad6e4066400893` |
| `sheffield_spong_2016.pdf` | J. Sheffield and D. A. Spong, "Catalyzed D-D stellarator reactor", Fusion Sci. Technol. 70, 36 (2016), DOI 10.13182/FST15-161, the accepted manuscript, a proof marked PREPRINT with pages 1 to 18 | <https://www.osti.gov/pages/servlets/purl/1261560> | `46216d80b4e4fb74cdd3dad65ba345c64118455aa589a9b66ec96cee90a60941` |
| `bosch_hale_1993_erratum.pdf` | H.-S. Bosch and G. M. Hale, erratum to "Improved formulas for fusion cross-sections and thermal reactivities", Nucl. Fusion 33, 1919 (1993), DOI 10.1088/0029-5515/33/12/513. IOP stamps each download, so a new one has another SHA-256 | <https://iopscience.iop.org/article/10.1088/0029-5515/33/12/513/pdf> | `6cab36994d5aea48ca415f7c703a1f7fc38d67a37e9f4be712574f9eb749d3eb` |
| `cfspopcon_9.0.2_bremsstrahlung.py` | cfspopcon v9.0.2, commit 344a6cc9cc5d0813667e7fa45070f79f618983a6, `cfspopcon/formulas/radiated_power/bremsstrahlung.py` (MIT licence) | <https://github.com/cfs-energy/cfspopcon/blob/v9.0.2/cfspopcon/formulas/radiated_power/bremsstrahlung.py> | `3ca7a9c94ea62d33d669d1586210472d2ae597422c0b01ca146f8986f8256e98` |
| `yamada_2005_abstract/iop_article_page.html` | The abstract page of H. Yamada et al., Nucl. Fusion 45, 1684 (2005), DOI 10.1088/0029-5515/45/12/024. The paper itself could not be opened | <https://iopscience.iop.org/article/10.1088/0029-5515/45/12/024/pdf> | `16617569a02d1c5657edc25ab5cf0081c7dead1fcfc0188a35c58c2c1b4bf2a0` |
| `yamada_2005_abstract/iss04_formula.gif` | The ISS04 scaling as the abstract prints it | <https://content.cld.iop.org/journals/0029-5515/45/12/024/revision1/nf193796in002.gif> | `31cd6f093dfdbbb7f96a2c01180d9405b2f8116122fe6b667d5e84fea360404f` |
| `sudo_1990_abstract/iop_article_page.html` | The abstract page of S. Sudo et al., Nucl. Fusion 30, 11 (1990), DOI 10.1088/0029-5515/30/1/002. The paper itself could not be opened | <https://iopscience.iop.org/article/10.1088/0029-5515/30/1/002/pdf> | `402f5ecf82380ca6b2f46bf91f05076f74da1a4eee39cd5e39cf1b639fb3e0fa` |
| `sudo_1990_abstract/confinement_formula.gif` | The scaling of the confinement time as the abstract prints it | <https://content.cld.iop.org/journals/0029-5515/30/1/002/revision1/nf_30_1_002inline1.gif> | `6ad3b856f10000a966300ccf4d7144c0cd45f75a5e8ffbb36c82190cedc620b3` |
| `sudo_1990_abstract/density_limit_formula.gif` | The density limit as the abstract prints it | <https://content.cld.iop.org/journals/0029-5515/30/1/002/revision1/nf_30_1_002inline2.gif> | `200494f587e94e4341d7bbb44f9eedd5a966fab87614a8430e631ce112063658` |
| `sudo_1990_abstract/beta_limit_formula.gif` | The limit of the beta as the abstract prints it | <https://content.cld.iop.org/journals/0029-5515/30/1/002/revision1/nf_30_1_002inline5.gif> | `4674e7773994a476ec0302343040d5318ce73daa1958604d9e3282e829c66367` |
