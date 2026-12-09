# Data of other projects

A file here is read by a comparison of `docs/validation.md` and by the test that holds
its numbers. It is the file of its source, byte for byte, so that the reference code and
BForge read the same numbers.

| File | What it is | Source | Licence | SHA-256 |
|---|---|---|---|---|
| `input.LandremanPaul2021_QA` | The VMEC input of the precise quasi-axisymmetric configuration of M. Landreman and E. Paul, "Magnetic fields with precise quasisymmetry for plasma confinement", Phys. Rev. Lett. 128, 035001 (2022). Section 14.2 of `docs/validation.md` takes the boundary from it: the lines `RBC(n, m)` and `ZBS(n, m)`, in which the toroidal order comes first. | `tests/test_files/input.LandremanPaul2021_QA` of SIMSOPT 1.11.1 (<https://github.com/hiddenSymmetries/simsopt>, commit `c648630cfc5625863b291709c17015bcdcba13af`), where its git blob is `266361a13ba468a0c428c9765284d6c415fd60d2` | MIT, the licence of SIMSOPT, below | `4c6ba4bc391a69b5b6a5e84ff82df9b0ce92e20c42f2a47f89a9283fd5bc3458` |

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
