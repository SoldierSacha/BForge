# Names of quantities

Every file uses these names: the source, the tests, the docstrings and the documents. A
model's parameter names are these names, because `assemble` connects models through
them.

- Read this file before naming a quantity, and reuse the name that is here.
- Add a row in the pull request that introduces a new quantity.
- The hook `quantity-names` runs `tools/check_quantity_names.py`, which rejects a
  parameter of a public function that is in neither table below. `reference_` in
  front of a listed name is accepted.

## Physical quantities and constants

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
| Highest order of the Fourier series of a closed curve | `curve_order` | 1 |
| Curvature and torsion of a curve | `curve_curvature`, `curve_torsion` | 1/m |
| Length of a curve | `curve_length` | m |
| Variance of the speed of a curve, the magnitude of the derivative of its position with respect to its parameter, over the square of the mean of that speed, and the mean of it over the coils of a coil set | `curve_speed_variance`, `speed_variance` | 1 |
| Sum of the lengths of the coils of a coil set | `coil_set_length` | m |
| Radius of the circular cross-section of a conductor | `conductor_radius` | m |
| Force per length of coil | `force_per_length` | N/m |
| Fourier coefficients of the centre lines of a coil set, of shape `(C, M, 3)`: one `curve_coefficients` for each coil, padded with rows of zeros | `coil_set_coefficients` | m |
| Inductance matrix of a coil set: the self-inductances on its diagonal, the mutual inductances elsewhere | `inductance_matrix` | H |
| Current in each coil of a coil set | `coil_currents` | A |
| Ion temperature, as `k_B T` | `ion_temperature` | J |
| Fusion reactivity | `reactivity` | m^3/s |
| Plasma volume | `plasma_volume` | m^3 |
| Density of a species on the magnetic axis | `core_deuterium_density`, `core_tritium_density` | m^-3 |
| Density of any one species on the magnetic axis | `core_density` | m^-3 |
| Ion temperature on the magnetic axis | `core_ion_temperature` | J |
| Exponent of a `(1 - rho^2)^alpha` profile | `density_peaking`, `temperature_peaking` | 1 |
| Fusion power | `fusion_power` | W |
| Electron temperature, as `k_B T` | `core_electron_temperature` | J |
| Electron and total ion density on the magnetic axis | `core_electron_density`, `core_ion_density` | m^-3 |
| Line-averaged electron density | `line_averaged_density` | m^-3 |
| Average minor radius of the plasma | `minor_radius` | m |
| Major radius of the plasma | `major_radius` | m |
| Magnetic field strength on the magnetic axis | `magnetic_field_strength` | T |
| Residue of the closed field line near the centre line of the plasma boundary, `(2 - trace M) / 4` with the map `M` that takes the lines beside it through one field period. It is between 0 and 1 on a magnetic axis | `closed_line_residue` | 1 |
| Rotational transform at two thirds of the minor radius | `rotational_transform` | 1 |
| Factor applied to a confinement scaling | `confinement_enhancement` | 1 |
| Power lost by transport | `heating_power` | W |
| Heating power absorbed by the plasma, in steady state what it loses by transport and by radiation | `absorbed_power` | W |
| Power that the plasma radiates as bremsstrahlung | `bremsstrahlung_power` | W |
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
| Toroidal thickness of a coil, its winding pack inside insulation and a case, where `coil_thickness` is the radial one | `coil_toroidal_thickness` | m |
| Smallest gap between two coils of a plant, each its winding pack inside its insulation and its case. Negative where they overlap | `coil_coil_gap` | m |
| Gap that the straight line of `coil_coil_gap` gives for coils without thickness at the reference size: with the slopes 0 and -1 the smallest distance between the centre lines of two coils | `reference_coil_coil_distance` | m |
| Derivative of `coil_coil_gap` with respect to `coil_thickness`, and with respect to `coil_toroidal_thickness` | `coil_coil_gap_radial_slope`, `coil_coil_gap_toroidal_slope` | 1 |
| Number of coils | `coil_count` | 1 |
| Average major and minor radius of the coils | `coil_major_radius`, `coil_minor_radius` | m |
| Radial width of a winding pack, and its ratio to the toroidal width. On a coil given by a curve, the side along the normal of the pack, and its ratio to the side along the binormal | `winding_pack_width`, `winding_pack_ratio` | m, 1 |
| Angle of a winding pack about the tangent of its centre line, from the centroid frame | `winding_pack_rotation` | rad |
| Distance from the centre line of a coil along the normal and the binormal of its winding pack | `normal_offset`, `binormal_offset` | m |
| Number of places on each side of a cross-section at which a field is sampled | `side_point_count` | 1 |
| Fit parameters of the peak field on the coils, and the exponent with which its part that follows the winding pack goes with the ratio of the sides | `peak_field_offset`, `peak_field_slope`, `peak_field_ratio_exponent` | 1 |
| Largest magnetic field strength on the conductor | `peak_coil_field` | T |
| Fraction of the winding pack that is superconductor | `superconductor_fraction` | 1 |
| Current density in the superconductor, and its critical value | `superconductor_current_density`, `critical_current_density` | A/m^2 |
| Temperature of a conductor, in kelvin and not as an energy | `conductor_temperature` | K |
| Intrinsic strain of a superconductor | `conductor_strain` | 1 |
| Rise of the conductor temperature that brings a superconductor to its critical current | `temperature_margin` | K |
| Inductance of a coil set whose coils carry currents of the same magnitude: the sum of its inductance matrix, with the signs of both currents on each entry | `coil_set_inductance` | H |
| Magnetic energy stored in the coils | `stored_magnetic_energy` | J |
| Current in the conductor of a coil: that of one turn | `conductor_current` | A |
| Largest voltage across one coil while it is discharged after a quench | `dump_voltage` | V |
| Time constant with which the current of the coils is discharged after a quench | `dump_time` | s |
| Time from a quench to the start of the discharge | `quench_detection_time` | s |
| Fraction of the winding pack that is copper, and that is helium | `copper_fraction`, `helium_fraction` | 1 |
| Resistivity of copper at 273 K over that at 4 K, without a field | `residual_resistivity_ratio` | 1 |
| Electrical resistivity of copper | `copper_resistivity` | Ω·m |
| Heat capacity per volume of copper, and of helium at 0.6 MPa | `copper_heat_capacity`, `helium_heat_capacity` | J/(m^3·K) |
| Temperature that the place of a quench reaches, and the highest it may reach | `hot_spot_temperature`, `hot_spot_temperature_limit` | K |
| Current density in the superconductor at which the place of a quench reaches its temperature limit | `quench_current_density_limit` | A/m^2 |
| Largest force per length on the coils of a coil set | `peak_force_per_length` | N/m |
| Relative change of `peak_force_per_length`, and of `coil_set_inductance`, with the logarithm of the geometric mean distance of the winding pack from itself | `peak_force_slope`, `inductance_slope` | 1 |
| Stress with which the force on a winding pack presses on its insulation, and its largest value in a coil set | `winding_pack_stress`, `peak_winding_pack_stress` | Pa |
| Width of a superconducting tape | `tape_width` | m |
| Strain at the edge of a wound tape from bending in its plane, from twisting, and their sum | `tape_bending_strain`, `tape_torsional_strain`, `tape_strain` | 1 |
| Largest strain of the wound tape of a coil set | `peak_tape_strain` | 1 |
| Smallest distance between the centre lines of two coils of a coil set | `coil_coil_distance` | m |
| Smallest gap between the winding packs of two coils, and between the plasma and a winding pack. Negative where they overlap | `coil_coil_clearance`, `coil_plasma_clearance` | m |
| Smallest radius of curvature of the centre line of a coil, or of the turns at the corners of its winding pack | `bend_radius` | m |
| Smallest radius of curvature of the turns at the corners of a winding pack, where `bend_radius` is that of the centre line | `turn_bend_radius` | m |
| Points of the last closed flux surface, of shape `(P, 3)` | `plasma_surface_position` | m |
| Fourier coefficients of the last closed flux surface, of shape `(M + 1, 2N + 1, 2)`: entry `[m, n + N]` holds the cosine coefficient of the distance from the axis and the sine coefficient of the height, for the poloidal order `m` and the toroidal order `n` | `plasma_surface_coefficients` | m |
| Number of field periods of a stellarator | `field_period_count` | 1 |
| Number of points on the grid of the poloidal angle of a surface, and of its toroidal angle in half a field period | `poloidal_point_count`, `toroidal_point_count` | 1 |
| Unit normal of the last closed flux surface at each of its points, of shape `(P, 3)` | `plasma_surface_normal` | 1 |
| Area of the surface that each of its points stands for, of shape `(P,)` | `surface_element_area` | m^2 |
| Normal component that the field of the coils is to have at each point of the last closed flux surface, of shape `(P,)` | `target_normal_field` | T |
| Half the integral over a surface of the squared normal component of the magnetic field, and of its square over the squared field strength | `squared_flux`, `relative_squared_flux` | T^2·m^2, m^2 |
| Angle of the curve parameter over which the deviation of a coil from its design stays correlated: the length scale of its Gaussian kernel | `correlation_angle` | rad |
| Length of a smooth minimum: values within a few of it of the smallest share its weight | `smoothing_length` | m |
| Scale of a smooth maximum of a force per length, of a field strength and of a strain: values within a few of it of the largest share its weight | `smoothing_force_per_length`, `smoothing_field_strength`, `smoothing_strain` | N/m, T, 1 |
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

## Arguments that are not physical quantities

| Argument | Name in code |
|---|---|
| Function that gives the magnetic field at points | `field_function` |
| Path of a file to read | `file_path` |
| Number of the group of each coil of a coils file of MAKEGRID, and its name | `group_numbers`, `group_names` |
| Number of steps of a field line, of turns of a Poincaré section and of steps in each turn | `step_count`, `turn_count`, `steps_per_turn` |
| Models of an assembly by the name of the quantity each computes, and those added to a plant | `models`, `extra_models` |
| Name of a quantity in a constraint, and the value or the quantity that bounds it | `quantity`, `bound` |
| Assembly to optimize, name of the quantity to minimize, bounds of the quantities that vary, values of those that do not, constraints, starting values and largest number of iterations | `assembly`, `minimize`, `variables`, `fixed`, `constraints`, `start`, `iteration_limit` |
| Assembly of the coils of a stellarator, and a value for each of its inputs by name | `coils`, `coil_values` |
| Function from the inputs at a design to inputs of the models that hold there, and the largest number of times that it is called | `corrections`, `pass_limit` |
