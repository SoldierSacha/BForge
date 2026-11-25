"""Tests of the constrained optimization of an assembly.

The optimizer is not a physics function, so the field invariants CLAUDE.md lists do
not apply. It is tested on problems whose optimum is known in closed form, on a plasma
problem whose optimum a brute-force scan finds independently, and on the conditions
that any constrained optimum must satisfy.
"""

from collections.abc import Callable
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose

from bforge import (
    DT_FUSION_ENERGY,
    KEV,
    MU_0,
    Assembly,
    Constraint,
    assemble,
    at_least,
    at_most,
    deuterium_tritium_reactivity,
    equal_to,
    fusion_power,
    iss04_loss_power,
    line_averaged_density,
    optimize,
    plasma_beta,
    sudo_density_limit,
    thermal_energy,
    torus_volume,
)


def squared_distance(first: jax.Array, second: jax.Array) -> jax.Array:
    return first**2 + second**2


def total(first: jax.Array, second: jax.Array) -> jax.Array:
    return first + second


PLANE = assemble({"squared_distance": squared_distance, "total": total})
PLANE_VARIABLES = {"first": (-5.0, 5.0), "second": (-5.0, 5.0)}


def test_closest_point_to_the_origin_on_a_half_plane() -> None:
    # Minimize x**2 + y**2 subject to x + y >= 1. By symmetry the optimum is on the line
    # x + y = 1 at x = y = 1/2, where the squared distance is 1/2.
    result = optimize(
        PLANE, "squared_distance", PLANE_VARIABLES, constraints=[at_least("total", 1.0)]
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.5, rtol=1e-6)
    assert_allclose(result.values["second"], 0.5, rtol=1e-6)
    assert_allclose(result.values["squared_distance"], 0.5, rtol=1e-6)


def test_equality_and_upper_bound_constraints() -> None:
    # Minimize x**2 + y**2 subject to x + y = 3 and x <= 1. Without the bound the optimum
    # is x = y = 3/2; the bound holds x at 1, so y = 2 and the squared distance is 5.
    plane = assemble(
        {"squared_distance": squared_distance, "total": total, "first_copy": lambda first: first}
    )

    result = optimize(
        plane,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[equal_to("total", 3.0), at_most("first_copy", 1.0)],
    )

    assert result.converged
    assert_allclose(result.values["first"], 1.0, rtol=1e-6)
    assert_allclose(result.values["second"], 2.0, rtol=1e-6)
    assert_allclose(result.values["squared_distance"], 5.0, rtol=1e-6)


def test_unconstrained_minimum_inside_the_bounds_and_on_a_bound() -> None:
    # (x - 2)**2 has its minimum at x = 2. With x limited to [3, 6] the minimum is at 3.
    parabola = assemble({"cost": lambda position, offset: (position - offset) ** 2})

    inside = optimize(parabola, "cost", {"position": (-10.0, 10.0)}, fixed={"offset": 2.0})
    on_bound = optimize(parabola, "cost", {"position": (3.0, 6.0)}, fixed={"offset": 2.0})

    assert inside.converged
    assert on_bound.converged
    assert_allclose(inside.values["position"], 2.0, rtol=1e-6)
    assert_allclose(on_bound.values["position"], 3.0, rtol=1e-9)
    assert_allclose(on_bound.values["cost"], 1.0, rtol=1e-9)


def test_one_quantity_can_bound_another() -> None:
    # Minimize x**2 + y**2 subject to x + y >= x**2 + y**2 + 3/8. On the diagonal x = y
    # this reads 2 x >= 2 x**2 + 3/8, which holds for 1/4 <= x <= 3/4, so the closest
    # feasible point to the origin is x = y = 1/4.
    plane = assemble(
        {
            "squared_distance": squared_distance,
            "total": total,
            "shifted_distance": lambda squared_distance: squared_distance + 0.375,
        }
    )

    result = optimize(
        plane,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[at_least("total", "shifted_distance")],
        start={"first": 0.5, "second": 0.5},
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.25, rtol=1e-5)
    assert_allclose(result.values["second"], 0.25, rtol=1e-5)


@pytest.mark.parametrize("bound", [1.0, 2.5])
def test_multiplier_is_the_sensitivity_of_the_optimum_to_the_bound(bound: float) -> None:
    # With x + y >= b the optimum is x = y = b / 2 and the minimized quantity is
    # b**2 / 2, whose derivative with respect to the bound is b.
    result = optimize(
        PLANE, "squared_distance", PLANE_VARIABLES, constraints=[at_least("total", bound)]
    )

    assert_allclose(result.multipliers, [bound], rtol=1e-5)


def test_multipliers_of_upper_bounds_equalities_and_inactive_constraints() -> None:
    # Minimize (x - 4)**2 + y**2 subject to x <= 1 (active), y = 2 (equality) and
    # x + y >= -50 (inactive). The optimum is (1, 2) with value 9 + 4 = 13.
    # Raising the bound on x to 1 + e gives (3 - e)**2 + 4: a derivative of -6.
    # Raising the equality to 2 + e gives 9 + (2 + e)**2: a derivative of +4.
    # The inactive constraint does not affect the optimum: a derivative of 0.
    assembly = assemble(
        {
            "cost": lambda first, second: (first - 4.0) ** 2 + second**2,
            "first_copy": lambda first: first,
            "second_copy": lambda second: second,
            "total": total,
        }
    )

    result = optimize(
        assembly,
        "cost",
        PLANE_VARIABLES,
        constraints=[
            at_most("first_copy", 1.0),
            equal_to("second_copy", 2.0),
            at_least("total", -50.0),
        ],
    )

    assert result.converged
    assert_allclose(result.values["cost"], 13.0, rtol=1e-6)
    assert_allclose(result.multipliers, [-6.0, 4.0, 0.0], rtol=1e-4, atol=1e-6)


def test_fusion_power_at_fixed_pressure_peaks_where_reactivity_over_temperature_squared_does() -> (
    None
):
    # At a fixed plasma pressure p = 2 n T, the density is n = p / (2 T) and the fusion
    # power density of a 50-50 mix is (n / 2)**2 <sigma v> E, proportional to
    # <sigma v> / T**2. The optimizer must find the temperature that a brute-force scan
    # of that ratio finds, near 13.5 keV.
    scan = np.linspace(5.0, 30.0, 250001)
    expected_temperature = scan[
        int(np.argmax(np.asarray(deuterium_tritium_reactivity(scan * KEV)) / scan**2))
    ]
    pressure = 1.0e6

    def power_density(ion_temperature: jax.Array) -> jax.Array:
        fuel_density = pressure / (2.0 * ion_temperature) / 2.0
        return DT_FUSION_ENERGY * fuel_density**2 * deuterium_tritium_reactivity(ion_temperature)

    plasma = assemble(
        {"negative_power_density": lambda ion_temperature: -power_density(ion_temperature)}
    )

    result = optimize(
        plasma, "negative_power_density", {"ion_temperature": (5.0 * KEV, 30.0 * KEV)}
    )

    assert result.converged
    assert 13.0 < expected_temperature < 14.0
    assert_allclose(result.values["ion_temperature"] / KEV, expected_temperature, rtol=1e-4)


def stellarator_plasma() -> Assembly:
    """A deuterium-tritium stellarator plasma, from its size and core values to its limits."""

    def fuel_density(core_electron_density: jax.Array) -> jax.Array:
        return 0.45 * core_electron_density

    def ion_density(core_electron_density: jax.Array) -> jax.Array:
        return 0.95 * core_electron_density

    def minor_radius(major_radius: jax.Array, aspect_ratio: jax.Array) -> jax.Array:
        return major_radius / aspect_ratio

    def density_fraction(line_averaged_density: jax.Array, density_limit: jax.Array) -> jax.Array:
        return line_averaged_density / density_limit

    return assemble(
        {
            "minor_radius": minor_radius,
            "plasma_volume": torus_volume,
            "core_deuterium_density": fuel_density,
            "core_tritium_density": fuel_density,
            "core_ion_density": ion_density,
            "core_electron_temperature": lambda core_ion_temperature: core_ion_temperature,
            "fusion_power": fusion_power,
            "thermal_energy": thermal_energy,
            "beta": plasma_beta,
            "line_averaged_density": lambda core_electron_density, density_peaking: (
                line_averaged_density(core_electron_density, density_peaking)
            ),
            "heating_power": iss04_loss_power,
            "density_limit": sudo_density_limit,
            "density_fraction": density_fraction,
        }
    )


PLASMA_FIXED = {
    "aspect_ratio": 9.8,
    "magnetic_field_strength": 9.0,
    "rotational_transform": 0.9,
    "confinement_enhancement": 1.0,
    "density_peaking": 0.35,
    "temperature_peaking": 1.2,
}
PLASMA_VARIABLES = {
    "major_radius": (5.0, 30.0),
    "core_electron_density": (5.0e19, 1.0e21),
    "core_ion_temperature": (5.0 * KEV, 40.0 * KEV),
}
PLASMA_CONSTRAINTS = [
    at_least("fusion_power", 2.7e9),
    at_most("density_fraction", 1.0),
    at_most("beta", 0.03),
]


def test_smallest_plasma_for_a_fusion_power_satisfies_every_constraint() -> None:
    # The smallest plasma that makes 2.7 GW within the Sudo density limit and a beta of
    # 3%. More fusion power needs more volume, density or temperature, so the power
    # constraint is active. With no cost on pressure the plasma uses all the beta it is
    # allowed, so that constraint is active too.
    result = optimize(
        stellarator_plasma(),
        "plasma_volume",
        PLASMA_VARIABLES,
        fixed=PLASMA_FIXED,
        constraints=PLASMA_CONSTRAINTS,
    )

    assert result.converged
    values = {name: float(value) for name, value in result.values.items()}
    assert_allclose(values["fusion_power"], 2.7e9, rtol=1e-6)
    assert_allclose(values["beta"], 0.03, rtol=1e-6)
    assert values["density_fraction"] <= 1.0 + 1e-6
    assert 5.0 < values["major_radius"] < 30.0
    # The quantities are consistent with one another at the optimum.
    assert_allclose(
        values["beta"],
        4.0 * MU_0 * values["thermal_energy"] / (3.0 * values["plasma_volume"] * 81.0),
        rtol=1e-12,
    )
    # A larger required power needs a larger plasma: the multiplier is positive.
    assert result.multipliers[0] > 0.0
    # More allowed beta permits a smaller plasma: the multiplier is negative.
    assert result.multipliers[2] < 0.0


def test_multiplier_of_the_plasma_problem_matches_a_finite_difference_of_the_optimum() -> None:
    def smallest_volume(required_power: float) -> float:
        result = optimize(
            stellarator_plasma(),
            "plasma_volume",
            PLASMA_VARIABLES,
            fixed=PLASMA_FIXED,
            constraints=[at_least("fusion_power", required_power), *PLASMA_CONSTRAINTS[1:]],
        )
        assert result.converged
        return float(result.values["plasma_volume"])

    reference = optimize(
        stellarator_plasma(),
        "plasma_volume",
        PLASMA_VARIABLES,
        fixed=PLASMA_FIXED,
        constraints=PLASMA_CONSTRAINTS,
    )
    finite_difference = (smallest_volume(2.727e9) - smallest_volume(2.673e9)) / 0.054e9

    assert_allclose(reference.multipliers[0], finite_difference, rtol=1e-3)


def test_an_infeasible_problem_does_not_converge_and_does_not_raise() -> None:
    # x + y >= 1 and x + y <= 0 cannot both hold.
    result = optimize(
        PLANE,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[at_least("total", 1.0), at_most("total", 0.0)],
    )

    assert not result.converged
    assert set(result.values) == {"first", "second", "squared_distance", "total"}


def test_the_result_reports_iterations_and_a_message() -> None:
    result = optimize(
        PLANE, "squared_distance", PLANE_VARIABLES, constraints=[at_least("total", 1.0)]
    )

    assert result.iteration_count > 0
    assert isinstance(result.message, str)
    assert all(isinstance(value, jax.Array) for value in result.values.values())
    assert all(value.dtype == jnp.float64 for value in result.values.values())


@pytest.mark.parametrize(
    ("minimize", "variables", "fixed", "constraints", "message"),
    [
        ("colour", PLANE_VARIABLES, {}, [], "colour"),
        ("squared_distance", {"first": (-5.0, 5.0)}, {}, [], "second"),
        ("squared_distance", PLANE_VARIABLES, {"first": 1.0}, [], "first"),
        ("squared_distance", {**PLANE_VARIABLES, "third": (0.0, 1.0)}, {}, [], "third"),
        ("squared_distance", PLANE_VARIABLES, {}, [at_least("colour", 1.0)], "colour"),
        ("squared_distance", PLANE_VARIABLES, {}, [at_most("total", "colour")], "colour"),
        ("squared_distance", {"first": (5.0, -5.0), "second": (-5.0, 5.0)}, {}, [], "first"),
    ],
)
def test_a_problem_that_names_unknown_quantities_is_refused(
    minimize: str,
    variables: dict[str, tuple[float, float]],
    fixed: dict[str, float],
    constraints: list[Constraint],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        optimize(PLANE, minimize, variables, fixed=fixed, constraints=constraints)


def test_a_start_outside_the_bounds_is_refused() -> None:
    with pytest.raises(ValueError, match="first"):
        optimize(PLANE, "squared_distance", PLANE_VARIABLES, start={"first": 9.0, "second": 0.0})


@pytest.mark.parametrize("shift", [0.9999, 0.999999, 1.0 - 1.0e-9, 1.0])
def test_an_objective_that_is_nearly_zero_at_the_start_is_still_minimized(shift: float) -> None:
    # Minimize x**2 + y**2 - c subject to x + y >= 1, starting at (0.6, 0.8), where the
    # objective is 1 - c. The constant does not move the optimum: x = y = 1/2, where the
    # objective is 1/2 - c and its derivative with respect to the bound is 1.
    plane = assemble(
        {"shifted": lambda first, second: first**2 + second**2 - shift, "total": total}
    )

    result = optimize(
        plane,
        "shifted",
        PLANE_VARIABLES,
        constraints=[at_least("total", 1.0)],
        start={"first": 0.6, "second": 0.8},
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.5, rtol=1e-5)
    assert_allclose(result.values["second"], 0.5, rtol=1e-5)
    assert_allclose(result.multipliers, [1.0], rtol=1e-4)


@pytest.mark.parametrize("limit", [1.0e3, 1.0e10, 1.0e30])
def test_an_objective_that_is_zero_at_the_start_with_wide_limits(limit: float) -> None:
    # Minimize x between -L and L. The start is the middle, where the objective is zero;
    # the minimum is at the lower limit.
    line = assemble({"cost": lambda position: position})

    result = optimize(line, "cost", {"position": (-limit, limit)})

    assert result.converged
    assert_allclose(result.values["position"], -limit, rtol=1e-9)


def test_a_point_that_is_not_an_optimum_is_never_reported_as_converged() -> None:
    # 1e6 (x - 2)**4 + (y - 1)**2 has its minimum at (2, 1). The steep first term hides
    # the slow second one from the optimizer's own stopping test, which stops with y far
    # from 1. Whatever point is returned, it may be called converged only if it is one.
    valley = assemble(
        {"cost": lambda first, second: 1.0e6 * (first - 2.0) ** 4 + (second - 1.0) ** 2}
    )

    result = optimize(
        valley,
        "cost",
        {"first": (-10.0, 10.0), "second": (-10.0, 10.0)},
        start={"first": 9.0, "second": -7.0},
    )

    is_at_the_optimum = abs(float(result.values["second"]) - 1.0) < 1e-3
    assert is_at_the_optimum or not result.converged


def test_a_point_that_violates_a_constraint_is_not_reported_as_converged() -> None:
    # With one iteration from (3, -4) the optimizer cannot reach the constraint
    # x + y >= 1, so the point it returns is neither feasible nor an optimum.
    result = optimize(
        PLANE,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[at_least("total", 1.0)],
        start={"first": 3.0, "second": -4.0},
        iteration_limit=1,
    )

    assert not result.converged
    assert result.iteration_count <= 1


def test_no_iterations_returns_the_start_as_not_converged() -> None:
    result = optimize(
        PLANE,
        "squared_distance",
        PLANE_VARIABLES,
        start={"first": 3.0, "second": -4.0},
        iteration_limit=0,
    )

    assert not result.converged
    assert_allclose(result.values["first"], 3.0, rtol=1e-12)
    assert_allclose(result.values["second"], -4.0, rtol=1e-12)


@pytest.mark.parametrize(("start_position", "expected"), [(0.5, 1.0), (-0.5, -1.0)])
def test_the_start_decides_which_local_minimum_is_found(
    start_position: float, expected: float
) -> None:
    # (x**2 - 1)**2 has two minima, at x = 1 and x = -1.
    double_well = assemble({"cost": lambda position: (position**2 - 1.0) ** 2})

    result = optimize(
        double_well, "cost", {"position": (-3.0, 3.0)}, start={"position": start_position}
    )

    assert result.converged
    assert_allclose(result.values["position"], expected, rtol=1e-4)


def test_an_equality_with_a_negative_sensitivity() -> None:
    # Minimize (x - 4)**2 + y**2 subject to y = -2. The optimum is (4, -2) with value 4.
    # Raising the required value to -2 + e gives (2 - e)**2: a derivative of -4, which an
    # inequality y >= -2 could not have, since relaxing it can only lower the optimum.
    assembly = assemble(
        {
            "cost": lambda first, second: (first - 4.0) ** 2 + second**2,
            "second_copy": lambda second: second,
        }
    )

    result = optimize(
        assembly, "cost", PLANE_VARIABLES, constraints=[equal_to("second_copy", -2.0)]
    )

    assert result.converged
    assert_allclose(result.values["second"], -2.0, rtol=1e-8)
    assert_allclose(result.multipliers, [-4.0], rtol=1e-5)


def test_multiplier_when_the_bound_is_another_quantity() -> None:
    # Minimize x**2 + y**2 subject to x + y >= x**2 + y**2 + 3/8, whose optimum is
    # x = y = 1/4. Adding e to the bound quantity moves the optimum along the diagonal to
    # the smaller root of 2 x = 2 x**2 + 3/8 + e, where dx/de = 1 / (2 - 4 x) = 1, so
    # the minimized 2 x**2 changes by 4 x dx/de = 1.
    plane = assemble(
        {
            "squared_distance": squared_distance,
            "total": total,
            "shifted_distance": lambda squared_distance: squared_distance + 0.375,
        }
    )

    result = optimize(
        plane,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[at_least("total", "shifted_distance")],
        start={"first": 0.5, "second": 0.5},
    )

    assert result.converged
    assert_allclose(result.multipliers, [1.0], rtol=1e-4)


def test_sensitivities_of_the_smallest_plasma_match_their_closed_forms() -> None:
    # At the optimum the density limit is not reached, so the temperature is free and
    # sits where the fusion power per volume is highest for the allowed beta. At that
    # temperature the power per volume does not depend on the size, so V = P / (P / V)
    # and dV/dP = V / P. Density is proportional to beta at fixed temperature and the
    # power per volume to density squared, so V is proportional to beta**-2 and
    # dV/dbeta = -2 V / beta.
    result = optimize(
        stellarator_plasma(),
        "plasma_volume",
        PLASMA_VARIABLES,
        fixed=PLASMA_FIXED,
        constraints=PLASMA_CONSTRAINTS,
    )

    assert result.converged
    volume = float(result.values["plasma_volume"])
    assert float(result.values["density_fraction"]) < 0.99
    assert_allclose(result.multipliers[0], volume / 2.7e9, rtol=1e-5)
    assert_allclose(result.multipliers[1], 0.0, atol=1e-9)
    assert_allclose(result.multipliers[2], -2.0 * volume / 0.03, rtol=1e-5)


def constraint_from_untyped_input(**fields: Any) -> Constraint:
    """Build a constraint as a caller without type checking could, with any field values."""
    return Constraint(**fields)


@pytest.mark.parametrize(
    ("variables", "fixed", "constraints", "message"),
    [
        ({"first": (-np.inf, 5.0), "second": (-5.0, 5.0)}, {}, [], "first"),
        ({"first": (-5.0, np.nan), "second": (-5.0, 5.0)}, {}, [], "first"),
        ({}, {"first": 1.0, "second": 2.0}, [], "variable"),
        (
            PLANE_VARIABLES,
            {},
            [constraint_from_untyped_input(quantity="total", relation="above", bound=1.0)],
            "above",
        ),
        (
            PLANE_VARIABLES,
            {},
            [constraint_from_untyped_input(quantity="total", relation="at_least", bound=None)],
            "total",
        ),
    ],
)
def test_a_malformed_problem_is_refused(
    variables: dict[str, tuple[float, float]],
    fixed: dict[str, float],
    constraints: list[Constraint],
    message: str,
) -> None:
    with pytest.raises(ValueError, match=message):
        optimize(PLANE, "squared_distance", variables, fixed=fixed, constraints=constraints)


def test_a_quantity_that_is_not_a_scalar_cannot_be_minimized_or_constrained() -> None:
    pair = assemble(
        {
            "both": lambda first, second: jnp.stack([first, second]),
            "squared_distance": squared_distance,
        }
    )

    with pytest.raises(ValueError, match="both"):
        optimize(pair, "both", PLANE_VARIABLES)
    with pytest.raises(ValueError, match="both"):
        optimize(pair, "squared_distance", PLANE_VARIABLES, constraints=[at_least("both", 0.0)])


@pytest.mark.parametrize("steepness", [1.0e4, 1.0e5, 1.0e6, 3.0e6, 1.0e7, 1.0e10])
def test_a_weak_direction_is_optimized_beside_a_variable_held_at_its_limit(
    steepness: float,
) -> None:
    # Minimize A (z - 3)**2 + (x + 0.5)**2 + (y + 0.8)**2 with every variable between -2
    # and 2, subject to x + y >= 1. The steep term holds z at its upper limit 2. For
    # the other two, stationarity along the constraint gives x = -0.5 + m / 2 and
    # y = -0.8 + m / 2 with x + y = 1, so m = 2.3, x = 0.65 and y = 0.35, and the
    # derivative of the optimum with respect to the bound is m = 2.3, whatever A is.
    assembly = assemble(
        {
            "cost": lambda first, second, third: (
                steepness * (third - 3.0) ** 2 + (first + 0.5) ** 2 + (second + 0.8) ** 2
            ),
            "total": total,
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (-2.0, 2.0), "second": (-2.0, 2.0), "third": (-2.0, 2.0)},
        constraints=[at_least("total", 1.0)],
        start={"first": 1.5, "second": 1.0, "third": 0.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.65, rtol=1e-5)
    assert_allclose(result.values["second"], 0.35, rtol=1e-5)
    assert_allclose(result.values["third"], 2.0, rtol=1e-9)
    assert_allclose(result.multipliers, [2.3], rtol=1e-5)


@pytest.mark.parametrize("steepness", [1.0e3, 1.0e7, 1.0e11, 1.0e13])
def test_a_valley_much_steeper_in_one_direction_than_the_other(steepness: float) -> None:
    # A (x - 2)**2 + (y - 1)**2 has its minimum at (2, 1) for every A.
    valley = assemble(
        {"cost": lambda first, second: steepness * (first - 2.0) ** 2 + (second - 1.0) ** 2}
    )

    result = optimize(
        valley,
        "cost",
        {"first": (-10.0, 10.0), "second": (-10.0, 10.0)},
        start={"first": 9.0, "second": -7.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], 2.0, rtol=1e-6)
    assert_allclose(result.values["second"], 1.0, rtol=1e-6)


@pytest.mark.parametrize("steepness", [1.0e6, 1.0e10])
def test_a_flat_direction_beside_a_steep_linear_term(steepness: float) -> None:
    # A x + y is smallest at the lower limit of both variables.
    slope = assemble({"cost": lambda first, second: steepness * first + second})

    result = optimize(
        slope,
        "cost",
        {"first": (-2.0, 2.0), "second": (-2.0, 2.0)},
        start={"first": 0.0, "second": -1.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], -2.0, rtol=1e-9)
    assert_allclose(result.values["second"], -2.0, rtol=1e-9)


def test_a_start_on_a_maximum_is_left_for_a_minimum() -> None:
    # The default start is the middle of the limits. For (x**2 - 1)**2 on (-3, 3) that
    # is x = 0, a local maximum where the gradient vanishes; the minima are at +1 and -1.
    double_well = assemble({"cost": lambda position: (position**2 - 1.0) ** 2})

    result = optimize(double_well, "cost", {"position": (-3.0, 3.0)})

    assert result.converged
    assert_allclose(abs(float(result.values["position"])), 1.0, rtol=1e-5)
    assert_allclose(result.values["cost"], 0.0, atol=1e-9)


@pytest.mark.parametrize(("peak", "expected"), [(1.0, -3.0), (-1.0, 3.0)])
def test_a_slope_with_negative_curvature_is_followed_downhill(peak: float, expected: float) -> None:
    # -(x - p)**2 on (-3, 3) curves downwards everywhere, so its minima are on the two
    # limits. From the middle the slope leads away from the peak at p, to the limit on
    # the other side.
    hill = assemble({"cost": lambda position: -((position - peak) ** 2)})

    result = optimize(hill, "cost", {"position": (-3.0, 3.0)})

    assert result.converged
    assert_allclose(result.values["position"], expected, rtol=1e-9)


@pytest.mark.parametrize(
    ("limits", "expected"), [((0.0, 3.0), 3.0), ((-3.0, 0.0), -3.0), ((-3.0, 3.0), 3.0)]
)
def test_a_start_on_a_maximum_at_a_limit_is_left(
    limits: tuple[float, float], expected: float
) -> None:
    # -x**2 has its maximum at x = 0, where the slope vanishes. Starting there, on a
    # limit or between the limits, the minimum is on a limit away from it.
    hill = assemble({"cost": lambda position: -(position**2)})

    result = optimize(hill, "cost", {"position": limits}, start={"position": 0.0})

    assert result.converged
    assert_allclose(abs(float(result.values["position"])), abs(expected), rtol=1e-9)
    assert_allclose(result.values["cost"], -9.0, rtol=1e-9)


def test_contradictory_constraints_stop_between_them_without_converging() -> None:
    # x + y >= 1 and x + y <= -1 cannot both hold. From the origin both are violated
    # equally and no step improves on that.
    result = optimize(
        PLANE,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[at_least("total", 1.0), at_most("total", -1.0)],
    )

    assert not result.converged


def test_a_constraint_that_holds_the_point_back_is_released() -> None:
    # Minimize (x - 1)**2 subject to x <= 3, starting on the constraint at x = 3. The
    # constraint is not what limits the optimum: the minimum is at x = 1 with the
    # constraint slack and a zero multiplier.
    parabola = assemble(
        {"cost": lambda position: (position - 1.0) ** 2, "copy": lambda position: position}
    )

    result = optimize(
        parabola,
        "cost",
        {"position": (-5.0, 5.0)},
        constraints=[at_most("copy", 3.0)],
        start={"position": 3.0},
    )

    assert result.converged
    assert_allclose(result.values["position"], 1.0, rtol=1e-6)
    assert_allclose(result.multipliers, [0.0], atol=1e-9)


def test_a_start_on_a_saddle_is_left_for_a_minimum() -> None:
    # x**2 - y**2 has a saddle at the origin. Its minimum on the square is at x = 0 with
    # y on either limit, where the cost is -9.
    saddle = assemble({"cost": lambda first, second: first**2 - second**2})

    result = optimize(
        saddle,
        "cost",
        {"first": (-3.0, 3.0), "second": (-3.0, 3.0)},
        start={"first": 1.0, "second": 0.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.0, atol=1e-6)
    assert_allclose(abs(float(result.values["second"])), 3.0, rtol=1e-9)
    assert_allclose(result.values["cost"], -9.0, rtol=1e-9)


@pytest.mark.parametrize("bound", [np.int64(1), np.float32(1.0), jnp.asarray(1.0)])
def test_a_bound_may_be_a_numpy_or_jax_scalar(bound: Any) -> None:
    result = optimize(
        PLANE, "squared_distance", PLANE_VARIABLES, constraints=[at_least("total", bound)]
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.5, rtol=1e-6)


@pytest.mark.parametrize("bound", [np.nan, np.inf])
def test_a_bound_that_is_not_finite_is_refused(bound: float) -> None:
    with pytest.raises(ValueError, match="total"):
        optimize(PLANE, "squared_distance", PLANE_VARIABLES, constraints=[at_least("total", bound)])


@pytest.mark.parametrize("steepness", [1.0e3, 3.0e6, 1.0e9])
def test_a_weak_direction_is_optimized_beside_a_limit_without_constraints(steepness: float) -> None:
    # A (x - 3)**2 + (y - 1)**2 with both variables between -2 and 2: the steep term
    # holds x at its upper limit 2, and y has its minimum at 1, whatever A is.
    assembly = assemble(
        {"cost": lambda first, second: steepness * (first - 3.0) ** 2 + (second - 1.0) ** 2}
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (-2.0, 2.0), "second": (-2.0, 2.0)},
        start={"first": 0.0, "second": -1.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], 2.0, rtol=1e-9)
    assert_allclose(result.values["second"], 1.0, rtol=1e-6)


@pytest.mark.parametrize(
    ("cost", "limits", "start_position"),
    [
        (lambda position: jnp.sqrt(position - 0.5), (0.0, 1.0), 0.2),
        (lambda position: jnp.log(position), (-1.0, 1.0), 0.0),
        (
            lambda position: jnp.where(position > 0.9, jnp.nan, (position - 0.3) ** 2),
            (0.0, 1.0),
            0.95,
        ),
    ],
)
def test_a_quantity_that_is_not_finite_does_not_converge_and_does_not_raise(
    cost: Callable[[jax.Array], jax.Array], limits: tuple[float, float], start_position: float
) -> None:
    # The square root of a negative number, the logarithm of zero and an explicit nan:
    # where the optimizer stops, the minimized quantity or its derivatives are not
    # numbers, so there is nothing to check an optimum against.
    undefined = assemble({"cost": cost})

    result = optimize(undefined, "cost", {"position": limits}, start={"position": start_position})

    assert not result.converged


@pytest.mark.parametrize(
    ("variables", "start"),
    [
        ({"first": ("low", 5.0), "second": (-5.0, 5.0)}, None),
        ({"first": (-5.0, 5.0, 7.0), "second": (-5.0, 5.0)}, None),
        ({"first": -5.0, "second": (-5.0, 5.0)}, None),
        ({"first": (-5.0, np.inf), "second": (-5.0, 5.0)}, None),
        (PLANE_VARIABLES, {"first": "middle"}),
        (PLANE_VARIABLES, {"first": np.nan}),
    ],
)
def test_limits_and_starts_that_are_not_numbers_are_refused(variables: Any, start: Any) -> None:
    with pytest.raises(ValueError, match="first"):
        optimize(PLANE, "squared_distance", variables, start=start)
