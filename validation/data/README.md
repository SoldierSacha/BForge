# Data of other projects

A file here is read by a comparison of `docs/validation.md` and by the test that holds
its numbers, so that the reference code and BForge read the same numbers. It is the file
of its source, byte for byte, or the lines of it that its row names, each unchanged.

| File | What it is | Source | Licence | SHA-256 |
|---|---|---|---|---|
| `input.LandremanPaul2021_QA` | The VMEC input of the precise quasi-axisymmetric configuration of M. Landreman and E. Paul, "Magnetic fields with precise quasisymmetry for plasma confinement", Phys. Rev. Lett. 128, 035001 (2022). Section 14.2 of `docs/validation.md` takes the boundary from it: the lines `RBC(n, m)` and `ZBS(n, m)`, in which the toroidal order comes first. | `tests/test_files/input.LandremanPaul2021_QA` of SIMSOPT 1.11.1 (<https://github.com/hiddenSymmetries/simsopt>, commit `c648630cfc5625863b291709c17015bcdcba13af`), where its git blob is `266361a13ba468a0c428c9765284d6c415fd60d2` | MIT, the licence of SIMSOPT, below | `4c6ba4bc391a69b5b6a5e84ff82df9b0ce92e20c42f2a47f89a9283fd5bc3458` |
| `coils.COIL_OPT_FREE_first_coil` | The first coil of a coils file of MAKEGRID with 40 modular coils, a benchmark of the coil optimization of STELLOPT: lines 1 to 131 of the file, which are the three lines of its header and the 128 lines of its first coil, and its last line, `end`. The 132 lines are unchanged. Sections 15.2 and 15.3 of `docs/validation.md` read it. | `BENCHMARKS/STELLOPT_TEST/COIL_OPT_FREE/coils.COIL_OPT_FREE` of STELLOPT (<https://github.com/PrincetonUniversity/STELLOPT>, commit `8f292717e0eb54c5f9c605bbf797b5e5dd8de141`), where its git blob is `26bf2908015f28c075cb069b99e14bc54e6dccc2` and its SHA-256 `c68565a4400c037865fea8d306ad87b9f4d68f03bf2512aed17aeb7370ca99a5` | MIT, the licence of STELLOPT, below | `dc251b117240adc60522c50b7298a9e33543300f7068df9958650760e0ad7121` |
| `NCSX.dat` | The Fourier coefficients of the three coils of NCSX that SIMSOPT ships: a row is a harmonic and holds, for each coil, the coefficients of the sine and of the cosine of x, of y and of z, in m. `get_ncsx_data` of SIMSOPT takes its first 26 rows. Section 12.8 of `docs/validation.md` compares clearances with the swept winding packs of these coils. | `simsopt/configs/NCSX.dat` of the wheel of SIMSOPT 1.11.1 (<https://github.com/hiddenSymmetries/simsopt>) that `tools/setup_reference.sh` installs, whose `RECORD` lists the file with this SHA-256 | MIT, the licence of SIMSOPT, below | `2b857ca137184d0f4b5e7fa271c6cf946cf7fdfa127a19ec302d4f9731db57a7` |

`validation/stellopt_coils_reader.f90` holds statements of
`LIBSTELL/Sources/Modules/biotsavart.f` of STELLOPT, at the same commit and under the
same licence.

## The licence of SIMSOPT

```text
MIT License

Copyright (c) 2023 Simsopt contributors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
```

## The licence of STELLOPT

```text
Copyright (c) 2020, Princeton Plasma Physics Laboratory and STELLOPT developers

Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated documentation files (the "Software"), to deal in the Software without restriction, including without limitation the rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit persons to whom the Software is furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
```
