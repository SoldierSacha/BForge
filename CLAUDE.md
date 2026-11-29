# BForge

Python platform for designing and optimizing fusion reactors, built on JAX and
starting with stellarators. The first release is magnetic field calculations. This
(will be) a public repository: every commit must be clean, documented, tested, and
consistent. The long-term vision is in `docs/proposal.md`; the chosen direction,
the roadmap and the decisions taken are in `docs/investigation.md`.

# Commands

- Install: `uv sync`
- Test: `uv run pytest`. Add `--no-cov` when running a subset, which cannot reach
  the coverage threshold.
- All checks (ruff format, ruff check, mypy, pylint duplicate-code and
  disallowed-name, silenced-check ban, pytest, numpydoc validation, gitleaks):
  `uv run pre-commit run --all-files --hook-stage manual`. The manual stage adds
  the gitleaks scan of the git history; without it gitleaks sees only staged
  changes. `.pre-commit-config.yaml` is the single source of truth for these; CI
  runs the same hooks.

# Before every commit

1. Run /verify.
2. Never silence a failing check (`# noqa`, `# type: ignore`, `# pragma: no cover`,
   skipped tests, config changes) without asking me first. Fix the root cause.
   The `no-silenced-checks` hook rejects these; once I approve an exception, add
   its file to that hook's `exclude`.

# Before every PR

I look PRs over but do not review them line by line, so the review has to happen
before the PR is opened.

Run /review-pr on the committed branch. It runs the code-simplifier agent once on
the branch's Python files, reviews the branch, fixes the findings that must be fixed, and
opens or updates the PR with its report as the description.

# Workflow

- For new or changed library behaviour in `src/`, run /feature-dev with a
  description of the task. It stops once, for my approval of the plan. For tooling,
  documentation and small fixes, implement directly.
- /feature-dev, /verify and /review-pr are this repo's process. Where a plugin's
  process skill overlaps with them (brainstorming, TDD, code review, finishing a
  branch), follow these and do not also run that skill.
- Before writing a helper, search src/ for an existing one and reuse it.
- Ask before adding any dependency. NumPy, JAX and SciPy are already approved.

# Code style

- Supports Python >=3.12: no newer syntax or stdlib features.
- Type hints on everything. NumPy-style docstrings on all public modules,
  functions, and classes, including units for every physical argument and return.
- Descriptive names only: no `data`, `tmp`, `val`, `res`, `arr`, `x2`.
  Loop indices `i, j, k` are fine.
- Constants are UPPER_SNAKE_CASE.
- Small, single-purpose functions. Prefer vectorized array operations over Python
  loops.
- No dead code, commented-out code, debug prints, or TODOs in commits.

# Physics conventions

- SI units everywhere, inside and outside the library: W, m^-3, J, not MW, 1e20 m^-3
  or keV. A plasma temperature is the energy `k_B T` in J; write `15 * KEV`. The
  temperature of a conductor is in K. A cost is in US dollars of 2010, a cost of
  energy in dollars per J (multiply by `MEGAWATT_HOUR` for dollars per MWh), and a
  rate per year is given per s: write `0.078 / YEAR`.
- Points and vectors are arrays of shape `(N, 3)` in Cartesian `(x, y, z)`.
  A single point is `(1, 3)`, not `(3,)`.
- Library code computes with `jax.numpy`, so that every public function can be
  differentiated, vectorized and compiled by JAX. Public functions accept NumPy or
  JAX arrays and return JAX arrays.
- Use these names in every file. Add a row when introducing a new quantity. A model's
  parameter names are these names: `assemble` connects models through them.

| Quantity              | Name in code       | Units |
|-----------------------|--------------------|-------|
| Magnetic field        | `magnetic_field`   | T     |
| Magnetic vector potential | `vector_potential` | T·m |
| Coil current          | `coil_current`     | A     |
| Position vector       | `position`         | m     |
| Coil radius           | `coil_radius`      | m     |
| Vertices of a filamentary coil | `filament_vertices` | m |
| Starting point of a field line | `start_position` | m |
| Arc-length step of a field line | `step_length` | m |
| Fourier coefficients of a closed curve, rows in the order constant, sine 1, cosine 1, sine 2, ... | `curve_coefficients` | m |
| Number of points on the uniform grid of a curve parameter | `point_count` | 1 |
| Curvature and torsion of a curve | `curve_curvature`, `curve_torsion` | 1/m |
| Length of a curve | `curve_length` | m |
| Radius of the circular cross-section of a conductor | `conductor_radius` | m |
| Force per length of coil | `force_per_length` | N/m |
| Fourier coefficients of the centre lines of a coil set, of shape `(C, M, 3)`: one `curve_coefficients` for each coil, padded with rows of zeros | `coil_set_coefficients` | m |
| Inductance matrix of a coil set: the self-inductances on its diagonal, the mutual inductances elsewhere | `inductance_matrix` | H |
| Current in each coil of a coil set | `coil_currents` | A |
| Ion temperature, as `k_B T` | `ion_temperature` | J |
| Fusion reactivity | `reactivity` | m^3/s |
| Plasma volume | `plasma_volume` | m^3 |
| Density of a species on the magnetic axis | `core_deuterium_density`, `core_tritium_density` | m^-3 |
| Ion temperature on the magnetic axis | `core_ion_temperature` | J |
| Exponent of a `(1 - rho^2)^alpha` profile | `density_peaking`, `temperature_peaking` | 1 |
| Fusion power | `fusion_power` | W |
| Electron temperature, as `k_B T` | `core_electron_temperature` | J |
| Electron and total ion density on the magnetic axis | `core_electron_density`, `core_ion_density` | m^-3 |
| Line-averaged electron density | `line_averaged_density` | m^-3 |
| Average minor radius of the plasma | `minor_radius` | m |
| Major radius of the plasma | `major_radius` | m |
| Magnetic field strength on the magnetic axis | `magnetic_field_strength` | T |
| Rotational transform at two thirds of the minor radius | `rotational_transform` | 1 |
| Factor applied to a confinement scaling | `confinement_enhancement` | 1 |
| Power lost by transport, or absorbed heating power | `heating_power` | W |
| Thermal energy of the plasma | `thermal_energy` | J |
| Ratio of the average plasma pressure to the magnetic pressure | `plasma_beta` | 1 |
| Largest line-averaged density of the Sudo scaling | `sudo_density_limit` | m^-3 |
| Effective ion charge | `effective_charge` | 1 |
| Area of the last closed flux surface, and of the first wall | `plasma_surface_area`, `first_wall_area` | m^2 |
| A quantity of the stellarator configuration at its reference size | `reference_` + the name, as in `reference_major_radius` | as the quantity |
| Smallest distance from the plasma to the centre line of a coil, and the distance the radial build needs | `coil_plasma_distance`, `required_coil_distance` | m |
| Derivative of `coil_plasma_distance` with respect to `minor_radius` | `coil_plasma_distance_slope` | 1 |
| Thickness of a layer of the radial build | `scrape_off_thickness`, `first_wall_thickness`, `blanket_thickness`, `shield_thickness`, `vessel_thickness`, `coil_case_thickness`, `winding_pack_insulation_thickness`, `coil_thickness` | m |
| Gap between the vacuum vessel and the coil | `vessel_coil_gap` | m |
| Number of coils | `coil_count` | 1 |
| Average major and minor radius of the coils | `coil_major_radius`, `coil_minor_radius` | m |
| Radial width of a winding pack, and its ratio to the toroidal width. On a coil given by a curve, the side along the normal of the pack, and its ratio to the side along the binormal | `winding_pack_width`, `winding_pack_ratio` | m, 1 |
| Angle of a winding pack about the tangent of its centre line, from the centroid frame | `winding_pack_rotation` | rad |
| Distance from the centre line of a coil along the normal and the binormal of its winding pack | `normal_offset`, `binormal_offset` | m |
| Number of places on each side of a cross-section at which a field is sampled | `side_point_count` | 1 |
| Fit parameters of the peak field on the coils | `peak_field_offset`, `peak_field_slope` | 1 |
| Largest magnetic field strength on the conductor | `peak_coil_field` | T |
| Fraction of the winding pack that is superconductor | `superconductor_fraction` | 1 |
| Current density in the superconductor, and its critical value | `superconductor_current_density`, `critical_current_density` | A/m^2 |
| Temperature of a conductor, in kelvin and not as an energy | `conductor_temperature` | K |
| Intrinsic strain of a superconductor | `conductor_strain` | 1 |
| Rise of the conductor temperature that brings a superconductor to its critical current | `temperature_margin` | K |
| Inductance of a coil set whose coils carry the same current: the sum of its inductance matrix | `coil_set_inductance` | H |
| Magnetic energy stored in the coils | `stored_magnetic_energy` | J |
| Largest force per length on the coils of a coil set | `peak_force_per_length` | N/m |
| Stress with which the force on a winding pack presses on its insulation, and its largest value in a coil set | `winding_pack_stress`, `peak_winding_pack_stress` | Pa |
| Width of a superconducting tape | `tape_width` | m |
| Strain at the edge of a wound tape from bending in its plane, from twisting, and their sum | `tape_bending_strain`, `tape_torsional_strain`, `tape_strain` | 1 |
| Neutron power per area of first wall, and its peak over its average | `neutron_wall_load`, `wall_load_peaking` | W/m^2, 1 |
| Fast-neutron fluence at the superconductor | `coil_neutron_fluence` | m^-2 |
| Time at full power | `full_power_time` | s |
| Heating power absorbed by the plasma from outside | `auxiliary_heating_power` | W |
| Heating power from outside that would hold the plasma in steady state | `required_heating_power` | W |
| Fraction of the alpha power that heats the plasma | `alpha_heating_fraction` | 1 |
| Heat released in the blanket per unit of neutron energy | `blanket_energy_multiplication` | 1 |
| Heat deposited in the coolants by the plasma and its neutrons | `thermal_power` | W |
| Power of the coolant pumps, and its ratio to the thermal power | `coolant_pumping_power`, `coolant_pumping_fraction` | W, 1 |
| Electric power per unit of heat, and absorbed heating power per unit of electric power | `thermal_efficiency`, `heating_efficiency` | 1 |
| Electric power generated, and delivered after the plant's own loads | `gross_electric_power`, `net_electric_power` | W |
| Electric power of the heating systems, of the cryogenic plant and of all other loads | `heating_electric_power`, `cryogenic_electric_power`, `base_electric_power` | W |
| Heat removed at the conductor temperature | `cryogenic_heat_load` | W |
| Fraction of the efficiency of an ideal refrigerator that the cryogenic plant reaches | `cryogenic_efficiency` | 1 |
| Volume of the first wall and blanket, and of the shield and gaps out to the coils | `blanket_volume`, `shield_volume` | m^3 |
| Volume of the coils with their local structure, and of the structure that supports them | `coil_volume`, `structure_volume` | m^3 |
| Volume of the cylinder that encloses the coils | `fusion_island_volume` | m^3 |
| Heating power the heating systems can deliver | `installed_heating_power` | W |
| Cost of the fusion island, direct capital cost and capital cost, in US dollars of 2010 | `fusion_island_cost`, `direct_capital_cost`, `capital_cost` | USD |
| Cost per time of running the plant | `operating_cost` | USD/s |
| Cost of the electric energy delivered | `cost_of_electricity` | USD/J |
| Factor for the interest paid during construction | `capitalization_factor` | 1 |
| Time the plant takes to build | `construction_time` | s |
| Fraction of the capital cost charged per time | `fixed_charge_rate` | 1/s |
| Fraction of the time at full power | `plant_availability` | 1 |
| Neutron energy per area of first wall that the blanket withstands | `blanket_fluence_limit` | J/m^2 |
| One kiloelectronvolt | `KEV` | J |
| One megawatt hour | `MEGAWATT_HOUR` | J |
| One year of 8760 hours, the year of the cost model | `YEAR` | s |
| Energy of one D-T reaction and of its products | `DT_FUSION_ENERGY`, `DT_ALPHA_ENERGY`, `DT_NEUTRON_ENERGY` | J |
| Vacuum permeability   | `MU_0`             | H/m   |

- `MU_0` is the CODATA 2022 value, 1.25663706127e-6 H/m
  (DOI 10.1103/RevModPhys.97.025002), not `4e-7 * pi`.
- Every physics function's docstring cites its equation and source (textbook with
  equation number, or DOI) in a `References` section.
- Array inputs are converted to `float64` and results are returned as `float64`.
  JAX computes in 32-bit unless 64-bit mode is on, so `bforge` enables it on import.
- Plasma and plant quantities (temperatures, densities, powers, sizes) are scalars.
  Functions broadcast over arrays of them and do not validate their shape.
- Every public function validates its point and vector arguments, and the arrays of
  a coil set, through the shared validation helpers in `src/bforge/_validation.py`,
  which raise `ValueError` on a wrong shape. Never validate inline.
- Scalar arguments are not validated. The docstring says what a non-physical
  value (a negative `coil_radius`) gives.
- Where a field diverges (a field point on a conductor), return `nan` or `inf`
  for that point. Never raise or emit a warning.
- A point of the right shape that lies outside a function's domain (an off-axis
  point given to an on-axis formula) returns `nan` for that point.
- Overflow or underflow of an intermediate value must not spoil a result when
  every input is zero or has a magnitude between 1e-30 and 1e30 in SI units.
  Outside that range, overflow, underflow and NumPy's floating-point warnings are
  acceptable: do not handle them, test them or report them in a review.
- Public names are re-exported from `bforge/__init__.py` and listed in `__all__`.
  Anything not exported there is private.

# Tests

- Every new function gets tests in `tests/`, mirroring the `src/` layout. pytest
  fails below 100% line and branch coverage of `bforge`.
- Validate physics against analytic results where possible (e.g. the on-axis
  field of a circular loop, the field of an infinite straight wire).
- Expected values come from the cited reference or an independent derivation,
  stated in the test. Never copy them from the output of the code under test.
- Test invariants as well as point values: zero divergence, linearity in
  `coil_current`, symmetry, and the far-field limit. Test every one that applies
  to the function, and state in the tests which do not and why (zero divergence
  cannot be tested for a field known only on a line). Include a case that a wrong
  prefactor or sign would fail.
- Compare floats with `numpy.testing.assert_allclose` and an explicit `rtol`.
- Docstring examples run as doctests, so keep them correct.

# Git

- Work on a branch and open a PR. Never commit to `main`.
- One logical change per commit. Imperative-mood messages ("Add loop field solver").
- Never commit secrets, `.env` files, or generated output (write it to `output/`).
  The one exception is the cell outputs of the notebooks in `examples/`, which are
  committed so that the notebooks can be read without running them.