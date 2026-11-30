# Source sheet: Singh et al., J. Plasma Phys. 86, 905860404 (2020), the coil centroid frame

**CONSISTENT.** `winding_pack_normal` and `winding_pack_binormal` equal Eqs. (3.1) to (3.4), turned by α in the sense of Eqs. (2.8), (2.9) and Fig. 1. They agree to 1.8e-15 on four curves with four profiles of α. The paper prints no number for the frame. Fig. 1 is its only check, and it agrees with the equations and with the code.

**Would change a number.** None. Two readings would change one, and the paper rules out both:
- Eqs. (2.8) and (2.9) alone, with x along n̂, give the opposite sense of α. Fig. 1 puts x along b̂. The other reading would move p by 2|sin α|, which is 1.13 at 0.6 rad.
- [2] calls the centroid "the center of mass", which read literally is the mean over arc length. Eq. (3.1) is the mean over φ, as the code has it.

**Read** (2026-11-29): `.reference/papers/singh_2020_finite_build_coils.pdf`, SHA-256 `7d01f680507bc3d85298ca607bd6740d1cc2c5a7f0e20baaef376cb9264f898e`, the journal version, 16 pp.
- I read the text of every page, pp. 4–7 as images at 150 dpi, Fig. 1 at 400 dpi and Fig. 2 at 400 and 600 dpi.
- To see what each source prints, I also read pp. 7–8 of [2] as images: `.reference/papers/mcgreivy_2020_focusadd.pdf`, McGreivy, Hudson and Zhu, arXiv:2009.00196v3.
- Scripts, in `validation/audits/singh_2020_checks/`, run from the repository root: `figure1_rotation.py`, `frame_reference.py` (plain Python, writes `output/audits/singh_2020/frame_reference.json`) and `centroid_and_near_radial.py` with `python3 -I`, then `frame_compare_bforge.py` with `uv run python`.

**Taken**
- **Eq. (2.1), p. 3:** `r(φ) = X_c,0 + Σ_{n=1}^{N_F} [X_c,n cos(nφ) + X_s,n sin(nφ)]`, where "X_c,0 is the centroid of the coil" and φ runs from 0 to 2π.
- **Eq. (3.1), p. 6:** `R = (1/2π) ∫_0^{2π} r(φ) dφ`. The text adds that "this centroid is simply the constant amplitude of the Fourier series given in (2.1), X_c,0", and defines `δ(φ) = r(φ) − X_c,0`.
- **Eqs. (3.2) to (3.4), p. 6:** `t̂ = (∂r/∂φ)/|∂r/∂φ|`, `n̂ = (δ − (δ·t̂)t̂)/|δ − (δ·t̂)t̂|` and `b̂ = t̂ × n̂`. The code is the same term by term: `_from_centroid` takes row 0 as X_c,0, and `_frame_at_points` builds the frame.
- **Eqs. (2.8) and (2.9), p. 4:** `x_f = r_f cos(α + α_f)` and `y_f = r_f sin(α + α_f)`, "in the plane of the winding pack". α "can vary at each point along the coil", as the series of Eq. (3.5).
  - The text does not say which axis is x. Fig. 1 (p. 5) draws α_f from b̂ towards n̂, so x is along b̂ and y along n̂.
  - The axes of the turned pack are then `q = cos α b̂ + sin α n̂` and `p = cos α n̂ − sin α b̂`, which are the code's p and q.
- **α = 0 is the centroid frame:** "initialized with A = 0, which is chosen to correspond with the coil centroid frame" (p. 9).
- **Citations in the docstrings that do not match the source:**
  - The docstrings cite "Eq. (11) of [2]" for n and b, but the formula they print is Singh Eq. (3.3), word for word. [2] Eq. (11), p. 8, prints `N = (δ − (δ·T))/‖δ − (δ·T)‖`, without the second T, and only its text says "perpendicular to T". `b = t × n` is Singh Eq. (3.4); in [2] it appears only in the text.
  - "The centroid is the average … over the curve parameter … the constant term …, as in [2]": Singh prints this, in Eq. (3.1) and the sentence after it. [2] says only "center of mass". On `GENERAL_CURVE` the mean over arc length lies (−0.004, 0.016, −0.030) m from X_c,0, which turns n by up to 1.7°.
  - Only [2] prints the rotation matrix, as its Eq. (9) on p. 7, and the code matches it. Singh gives the same sense only through Eqs. (2.8), (2.9) and Fig. 1. [2]'s own Fig. 3 draws α without a sign. If that α is positive, the figure turns v1 towards +B, which is the opposite of its Eq. (9).
  - "Away from the plasma" is not in Singh. "Away from the centroid" follows from Eq. (3.3), since n̂·δ > 0.
  - "Defined … there", at a straight point, matches p. 7. "Differentiable" is BForge's own claim.
  - No comment in `tests/test_winding_pack.py` names Singh. Its frame tests (lines 305–426) agree with Eqs. (3.3), (3.4) and Fig. 1.

**Checked against the source itself**
- **Eq. (3.1) against "R = X_c,0":** the mean of Eq. (2.1) over 4096 points differs from X_c,0 by at most 6e-15 m on each of the four curves.
- **Fig. 1 against Eqs. (2.8) and (2.9):** the filament lies at 55.9° in panel (a) and 73.2° in panel (b), so α = +17.3°.
  - The edges of the rectangle turn by +14.9° to +17.3°, and r_f measures 258 px in (a) and 254 px in (b).
  - n̂ and b̂ do not move.
  - Eq. (3.4) puts t̂ into the page, so the turn is n̂ → cos α n̂ − sin α b̂.
- **Fig. 2(a):** n̂ points away from X_c,0, about 9° from the drawn δ. The drawing is not an orthographic projection (row norms 395 and 334 px), so it cannot show handedness. Fig. 2(c) cannot be checked.
- **BForge against the plain-Python equations:** I used four curves.
  - The curves are a circle 2 m off the origin, a closed toroidal helix, (cos φ, sin φ + sin 3φ/9, 0) at r'' = 0, where the Frenet |dt̂/dφ| = 7.5e-11, and `GENERAL_CURVE`.
  - The rotations are α = 0, 0.6, π/2 and 0.4 + 0.3 sin 2φ.
  - The largest |Δp| and |Δq| is 1.8e-15.
  - On the circle at φ = 0 both give n = (1, 0, 0) and b = (0, 0, −1), and at α = π/2 both give p = (0, 0, 1) and q = (1, 0, 0).

**Where the data stop.** The frame is a definition, and the paper gives no numbers for it.
- **Where the frame fails (p. 7):** "not true in the specific case where a coil segment is oriented parallel to a ray originating from the coil centroid. Such coil segments are avoided".
- **What BForge does there:** it returns nan at the exact point, which I checked.
- **What the docstring leaves out:** near such a point the normal turns fast. On the curve of `centroid_and_near_radial.py` with ε = 0.1, 0.01 and 0.001 it turns at up to 234, 1.6e3 and 1.6e4 rad/m, against a median of 0.5–0.65 rad/m. Corrected 2026-11-30: this line gave those rates as the ones with the tangent 0.1, 0.01 and 0.001 rad off the ray, which is its angle at φ = 0. They occur near φ = 4.13, where the tangent is 1.16, 0.056 and 0.0056 rad off the ray and the curvature of the curve is 253, 90 and 89 m⁻¹. Section 10 of `docs/validation.md` has the rates at each point.
- **The paper's coils:**
  - HSX: R 1.2 m, a 0.12 m, a pack of 6 × 12 cm, 150 kA.
  - WISTELL-A: 2.0 m, 0.3 m, 7.5 × 15 cm, 590 kA.
  - N_α ≤ 5, and α reaches "almost π/2" (p. 9).

**What the quantity is.** t̂, n̂ and b̂ are dimensionless unit vectors. The paper gives no unit for α, but "almost π/2" and "does not exceed 0.5" (p. 9) imply rad. φ is not arc length.

**The source says** (not verified):
- The vectors of the Frenet frame oscillate where ∂t̂/∂φ ≪ 1, as Fig. 2(b) shows.
- OMIC is the authors' code.
- [2] says that this frame was "introduced in [11]", which is Singh.

**Not checked**
- The code of OMIC, so whether its α has the sense of Fig. 1.
- The α curves of Figs. 4 and 6 and Tables 1 and 2. BForge takes nothing from them, and the paper prints no coil coefficients.
- Which side of the pack lies along n̂.
