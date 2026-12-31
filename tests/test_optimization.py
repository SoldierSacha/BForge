"""Tests of the constrained optimization of an assembly.

The optimizer is not a physics function, so the field invariants CLAUDE.md lists do
not apply. It is tested on problems whose optimum is known in closed form, on a plasma
problem whose optimum a brute-force scan finds independently, and on the conditions
that any constrained optimum must satisfy.
"""

import inspect
import itertools
import math
from collections.abc import Callable
from fractions import Fraction
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import NDArray

import bforge._active_set as active_set
from bforge import (
    DT_FUSION_ENERGY,
    KEV,
    MU_0,
    Assembly,
    Constraint,
    assemble,
    at_least,
    at_most,
    bremsstrahlung_power,
    deuterium_tritium_reactivity,
    equal_to,
    fusion_power,
    iss04_loss_power,
    line_averaged_density,
    optimization,
    optimize,
    plasma_beta,
    sudo_density_limit,
    thermal_energy,
    torus_volume,
)
from bforge._active_set import Refinement, ScaledProblem
from bforge.optimization import (
    _constraint_scale,
    _first_derivatives,
    _first_primes,
    _further_starts,
    _halton_points,
    _margin_sizes,
    _remember_last,
    _run,
    _second_derivatives,
    _second_derivatives_of_each,
    _two_runs,
    _violated_where_undefined,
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
            "bremsstrahlung_power": bremsstrahlung_power,
            "absorbed_power": lambda heating_power, bremsstrahlung_power: (
                heating_power + bremsstrahlung_power
            ),
            "density_limit": sudo_density_limit,
            "density_fraction": density_fraction,
        }
    )


PLASMA_FIXED = {
    "aspect_ratio": 9.8,
    "magnetic_field_strength": 9.0,
    "rotational_transform": 0.9,
    "confinement_enhancement": 1.0,
    "effective_charge": 1.0,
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
    assert_allclose(result.multipliers[1], 0.0, rtol=0.0, atol=1e-9)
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


@pytest.mark.parametrize("steepness", [1.0e6, 1.0e10, 1.0e14])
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
    assert_allclose(result.values["cost"], 0.0, rtol=0.0, atol=1e-9)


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
    assert_allclose(result.multipliers, [0.0], rtol=0.0, atol=1e-9)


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
    assert_allclose(result.values["first"], 0.0, rtol=0.0, atol=1e-6)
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


STEEP_HOLD = [1.0, 1.0e4, 1.0e8, 1.0e12]


@pytest.mark.parametrize("steepness", STEEP_HOLD)
def test_a_newton_step_that_a_limit_stops_is_followed_along_the_limit(steepness: float) -> None:
    # q = (x**2 + y**2) / 2 + 0.9 x y - 0.91 x - 2 y with x and y between 0 and 4 is
    # strictly convex: its Hessian [[1, 0.9], [0.9, 1]] has determinant 0.19. At (0, 2)
    # dq/dy = 2 - 2 = 0 and dq/dx = 1.8 - 0.91 = 0.89 > 0 with x on its lower limit, so
    # that is the minimum, where q = 2 - 4 = -2. From the start (0, 1) the Newton step
    # of the free pair points to x = -0.89 / 0.19 = -4.68 and is stopped by the limit
    # at once. The steep term A (z - 3)**2 holds z at its upper limit 2 and adds A.
    assembly = assemble(
        {
            "cost": lambda first, second, third: (
                steepness * (third - 3.0) ** 2
                + 0.5 * (first**2 + second**2)
                + 0.9 * first * second
                - 0.91 * first
                - 2.0 * second
            )
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (0.0, 4.0), "second": (0.0, 4.0), "third": (-2.0, 2.0)},
        start={"first": 0.0, "second": 1.0, "third": 0.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.0, rtol=0.0, atol=1e-9)
    assert_allclose(result.values["second"], 2.0, rtol=1e-6)
    assert_allclose(result.values["third"], 2.0, rtol=1e-9)


@pytest.mark.parametrize("steepness", STEEP_HOLD)
def test_multiplier_of_a_constraint_beside_a_limit_and_a_steep_variable(steepness: float) -> None:
    # Minimize A (z - 3)**2 + (x - 2)**2 + (y - 0.9)**2 with x in (0, 4), y in (0, 1)
    # and z in (-2, 2), subject to x - y <= c with c = 0.5. On the line x = y + c the
    # cost of x and y is smallest at y = 1.2, beyond the limit of y, so y = 1, x = 1.5
    # and z = 2. There the cost is A + (c - 1)**2 + 0.01, whose derivative with respect
    # to c is 2 (c - 1) = -1, whatever A is.
    assembly = assemble(
        {
            "cost": lambda first, second, third: (
                steepness * (third - 3.0) ** 2 + (first - 2.0) ** 2 + (second - 0.9) ** 2
            ),
            "gap": lambda first, second: first - second,
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (0.0, 4.0), "second": (0.0, 1.0), "third": (-2.0, 2.0)},
        constraints=[at_most("gap", 0.5)],
    )

    assert result.converged
    assert_allclose(result.values["first"], 1.5, rtol=1e-6)
    assert_allclose(result.values["second"], 1.0, rtol=1e-9)
    assert_allclose(result.values["third"], 2.0, rtol=1e-9)
    assert_allclose(result.multipliers, [-1.0], rtol=1e-5)


@pytest.mark.parametrize("steepness", STEEP_HOLD)
def test_a_constraint_that_holds_the_point_back_is_released_beside_a_steep_variable(
    steepness: float,
) -> None:
    # Minimize A (z - 3)**2 + (x - 1)**2 subject to x <= 3, from x = 3 on the
    # constraint. The steep term holds z at its upper limit 2. The constraint is not
    # what limits x: its minimum is at x = 1, with the constraint slack and a zero
    # multiplier, however large the multiplier of the limit on z is beside it.
    assembly = assemble(
        {
            "cost": lambda position, third: steepness * (third - 3.0) ** 2 + (position - 1.0) ** 2,
            "copy": lambda position: position,
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"position": (-5.0, 5.0), "third": (-2.0, 2.0)},
        constraints=[at_most("copy", 3.0)],
        start={"position": 3.0, "third": 0.0},
    )

    assert result.converged
    assert_allclose(result.values["position"], 1.0, rtol=1e-6)
    assert_allclose(result.values["third"], 2.0, rtol=1e-9)
    assert_allclose(result.multipliers, [0.0], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize("steepness", [1.0, 1.0e3, 1.0e6, 1.0e9])
@pytest.mark.parametrize("start", [None, {"first": 9.0, "second": -7.0}])
def test_a_valley_that_is_not_aligned_with_the_variables(
    steepness: float, start: dict[str, float] | None
) -> None:
    # A (x - y)**2 + (y - 1)**2 is a sum of squares that vanishes only at x = y = 1,
    # for every A > 0. Its Hessian [[2 A, -2 A], [-2 A, 2 A + 2]] couples the two
    # variables: the valley floor runs along x = y.
    valley = assemble(
        {"cost": lambda first, second: steepness * (first - second) ** 2 + (second - 1.0) ** 2}
    )

    result = optimize(
        valley, "cost", {"first": (-10.0, 10.0), "second": (-10.0, 10.0)}, start=start
    )

    assert result.converged
    assert_allclose(result.values["first"], 1.0, rtol=1e-6)
    assert_allclose(result.values["second"], 1.0, rtol=1e-6)


@pytest.mark.parametrize("steepness", [1.0, 1.0e6, 1.0e11])
@pytest.mark.parametrize(
    ("start", "expected"),
    [
        ({"first": 9.0, "second": -7.0}, [-102.01]),
        ({"first": 2.0, "second": 0.1}, [-102.01, -98.01]),
    ],
)
def test_a_saddle_beside_a_steep_direction_is_left(
    steepness: float, start: dict[str, float], expected: list[float]
) -> None:
    # A (x - 2)**2 - (y - 0.1)**2 curves downwards along y everywhere, so no point
    # between the limits is a minimum: the minima are at x = 2 with y = -10, where the
    # cost is -10.1**2 = -102.01, and with y = +10, where it is -9.9**2 = -98.01. From
    # y = -7 the slope leads to the first. The saddle itself, (2, 0.1), has no slope
    # and may be left either way.
    saddle = assemble(
        {"cost": lambda first, second: steepness * (first - 2.0) ** 2 - (second - 0.1) ** 2}
    )

    result = optimize(
        saddle, "cost", {"first": (-10.0, 10.0), "second": (-10.0, 10.0)}, start=start
    )

    assert result.converged
    assert_allclose(result.values["first"], 2.0, rtol=1e-6)
    assert_allclose(abs(float(result.values["second"])), 10.0, rtol=1e-9)
    assert min(abs(float(result.values["cost"]) - value) for value in expected) < 1e-6


def test_a_maximum_on_a_constraint_is_left_into_the_feasible_side() -> None:
    # -x**2 with x between -3 and 3 and the constraint x >= 0, from x = 0: the
    # constraint holds with equality and a zero multiplier there, and the cost falls
    # on its feasible side all the way to x = 3, where it is -9.
    hill = assemble({"cost": lambda position: -(position**2), "copy": lambda position: position})

    result = optimize(
        hill,
        "cost",
        {"position": (-3.0, 3.0)},
        constraints=[at_least("copy", 0.0)],
        start={"position": 0.0},
    )

    assert result.converged
    assert_allclose(result.values["position"], 3.0, rtol=1e-9)
    assert_allclose(result.multipliers, [0.0], rtol=0.0, atol=1e-9)


def test_a_saddle_on_a_constraint_is_left_into_the_feasible_side() -> None:
    # x**2 - y**2 with both variables between -3 and 3 and the constraint y >= 0, from
    # (1, 0). On the constraint the cost is x**2, smallest at the origin, but it falls
    # as y grows: the minimum is at (0, 3), where the cost is -9.
    saddle = assemble(
        {"cost": lambda first, second: first**2 - second**2, "copy": lambda second: second}
    )

    result = optimize(
        saddle,
        "cost",
        {"first": (-3.0, 3.0), "second": (-3.0, 3.0)},
        constraints=[at_least("copy", 0.0)],
        start={"first": 1.0, "second": 0.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.0, rtol=0.0, atol=1e-6)
    assert_allclose(result.values["second"], 3.0, rtol=1e-9)
    assert_allclose(result.values["cost"], -9.0, rtol=1e-9)


def test_a_maximum_in_a_corner_is_left_along_a_limit() -> None:
    # -(x + y)**2 with x between 0 and 3 and y between -3 and 0, from the corner (0, 0),
    # which is the largest value on the square. The direction of negative curvature,
    # along x = y, leaves the square both ways, but the cost also falls along either
    # limit alone, to (3, 0) or (0, -3), where it is -9.
    ridge = assemble({"cost": lambda first, second: -((first + second) ** 2)})

    result = optimize(
        ridge,
        "cost",
        {"first": (0.0, 3.0), "second": (-3.0, 0.0)},
        start={"first": 0.0, "second": 0.0},
    )

    assert result.converged
    assert_allclose(result.values["cost"], -9.0, rtol=1e-9)
    assert_allclose(float(result.values["first"]) - float(result.values["second"]), 3.0, rtol=1e-9)


def test_a_saddle_in_a_corner_is_left_only_by_leaving_both_limits() -> None:
    # x y with x between 0 and 1 and y between -1 and 0, from the corner (0, 0). Along
    # either limit alone the cost stays zero. It falls only where x grows and y
    # shrinks together, to (1, -1), where it is -1.
    saddle = assemble({"cost": lambda first, second: first * second})

    result = optimize(
        saddle,
        "cost",
        {"first": (0.0, 1.0), "second": (-1.0, 0.0)},
        start={"first": 0.0, "second": 0.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], 1.0, rtol=1e-9)
    assert_allclose(result.values["second"], -1.0, rtol=1e-9)


def test_a_corner_that_is_a_minimum_between_two_ways_up_is_kept() -> None:
    # -x y with x between 0 and 1 and y between -1 and 0 is zero on both limits through
    # the corner (0, 0) and positive everywhere else on the square, so the corner is a
    # minimum, although the curvature along x = y is negative: that direction leaves
    # the square both ways.
    saddle = assemble({"cost": lambda first, second: -first * second})

    result = optimize(
        saddle,
        "cost",
        {"first": (0.0, 1.0), "second": (-1.0, 0.0)},
        start={"first": 0.0, "second": 0.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.0, rtol=0.0, atol=1e-12)
    assert_allclose(result.values["second"], 0.0, rtol=0.0, atol=1e-12)


def test_a_wide_variable_beside_a_narrow_one() -> None:
    # 1e6 (x - 1)**2 + (y - 0.3)**2 has its minimum at (1, 0.3). With x between 0 and
    # 1e6 that minimum is a millionth of the way between the limits of x.
    assembly = assemble(
        {"cost": lambda first, second: 1.0e6 * (first - 1.0) ** 2 + (second - 0.3) ** 2}
    )

    result = optimize(assembly, "cost", {"first": (0.0, 1.0e6), "second": (0.0, 1.0)})

    assert result.converged
    assert_allclose(result.values["first"], 1.0, rtol=1e-6)
    assert_allclose(result.values["second"], 0.3, rtol=1e-6)


def test_a_curved_constraint_makes_a_point_a_minimum() -> None:
    # Minimize -x subject to x**2 + y**2 <= b with b = 1. The optimum is (sqrt(b), 0)
    # with cost -sqrt(b), whose derivative with respect to b is -1 / (2 sqrt(b)) = -1/2.
    # The cost has no curvature: the point is a minimum only through the curvature of
    # the constraint in the Lagrangian.
    disc = assemble(
        {
            "cost": lambda first: -first,
            "radius_squared": lambda first, second: first**2 + second**2,
        }
    )

    result = optimize(
        disc,
        "cost",
        {"first": (-5.0, 5.0), "second": (-5.0, 5.0)},
        constraints=[at_most("radius_squared", 1.0)],
        start={"first": 0.3, "second": 0.7},
    )

    assert result.converged
    assert_allclose(result.values["first"], 1.0, rtol=1e-6)
    assert_allclose(result.values["second"], 0.0, rtol=0.0, atol=1e-6)
    assert_allclose(result.multipliers, [-0.5], rtol=1e-6)


def test_a_curved_constraint_makes_a_stationary_point_a_maximum() -> None:
    # Minimize -x subject to x - y**2 <= b with b = 1, x between -5 and 5 and y between
    # -1.5 and 1.5, from the origin. By symmetry the optimizer reaches (1, 0), where the
    # gradient is balanced by the constraint. But along the boundary x = 1 + y**2 the
    # cost -1 - y**2 falls both ways: the minima are at y = +1.5 and -1.5 with
    # x = b + 2.25 = 3.25 and cost -b - 2.25, whose derivative with respect to b is -1.
    parabola = assemble(
        {"cost": lambda first: -first, "gap": lambda first, second: first - second**2}
    )

    result = optimize(
        parabola,
        "cost",
        {"first": (-5.0, 5.0), "second": (-1.5, 1.5)},
        constraints=[at_most("gap", 1.0)],
        start={"first": 0.0, "second": 0.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], 3.25, rtol=1e-6)
    assert_allclose(abs(float(result.values["second"])), 1.5, rtol=1e-9)
    assert_allclose(result.multipliers, [-1.0], rtol=1e-6)


def test_a_curved_equality() -> None:
    # Minimize x + y subject to x**2 + y**2 = b with b = 2. The optimum is
    # x = y = -sqrt(b / 2) = -1 with cost -sqrt(2 b), whose derivative with respect to
    # b is -1 / sqrt(2 b) = -1/2. The start (1, 1) is the maximum on the circle.
    circle = assemble(
        {
            "cost": lambda first, second: first + second,
            "radius_squared": lambda first, second: first**2 + second**2,
        }
    )

    result = optimize(
        circle,
        "cost",
        {"first": (-5.0, 5.0), "second": (-5.0, 5.0)},
        constraints=[equal_to("radius_squared", 2.0)],
        start={"first": 1.0, "second": 1.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], -1.0, rtol=1e-6)
    assert_allclose(result.values["second"], -1.0, rtol=1e-6)
    assert_allclose(result.multipliers, [-0.5], rtol=1e-6)


def test_multiplier_of_a_constraint_through_a_corner_of_the_limits() -> None:
    # Minimize -x + y / 2 with x and y between 0 and 1, subject to y - x >= b with
    # b = 0. The optimum is the corner (1, 1), where the constraint and both upper
    # limits hold with equality. For b > 0 it moves to (1 - b, 1), where the cost is
    # -1/2 + b: a derivative of 1. For b < 0 it moves to (1, 1 + b), where the cost is
    # -1/2 + b / 2: a derivative of 1/2. The multipliers that balance the gradient give
    # the constraint any value between the two.
    assembly = assemble(
        {
            "cost": lambda first, second: -first + 0.5 * second,
            "gap": lambda first, second: second - first,
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (0.0, 1.0), "second": (0.0, 1.0)},
        constraints=[at_least("gap", 0.0)],
    )

    assert result.converged
    assert_allclose(result.values["first"], 1.0, rtol=1e-9)
    assert_allclose(result.values["second"], 1.0, rtol=1e-9)
    assert 0.5 - 1e-9 <= result.multipliers[0] <= 1.0 + 1e-9


@pytest.mark.parametrize("is_upper_first", [True, False])
def test_multipliers_of_two_inequalities_that_pin_a_variable(is_upper_first: bool) -> None:
    # Minimize x between 0 and 1 subject to x >= 1/2 and x <= 1/2, whose gradients are
    # opposite. Lowering the first bound to b lets x follow it, a derivative of 1.
    # Raising the second bound changes nothing, a derivative of 0. No other change of
    # either bound leaves a feasible point.
    line = assemble({"cost": lambda position: position, "copy": lambda position: position})
    lower, upper = at_least("copy", 0.5), at_most("copy", 0.5)

    result = optimize(
        line,
        "cost",
        {"position": (0.0, 1.0)},
        constraints=[upper, lower] if is_upper_first else [lower, upper],
        start={"position": 0.5},
    )

    assert result.converged
    assert_allclose(result.values["position"], 0.5, rtol=1e-9)
    expected = [0.0, 1.0] if is_upper_first else [1.0, 0.0]
    assert_allclose(result.multipliers, expected, rtol=0.0, atol=1e-9)


IDLE_NAMES = [f"idle_{index}" for index in range(12)]


class ModelOfNamedInputs:
    """A model whose parameter names are given as a list, which `assemble` reads."""

    def __init__(self, names: list[str], combine: Callable[[list[jax.Array]], jax.Array]) -> None:
        self.__signature__ = inspect.Signature(
            [inspect.Parameter(name, inspect.Parameter.POSITIONAL_OR_KEYWORD) for name in names]
        )
        self._names = names
        self._combine = combine

    def __call__(self, **values: jax.Array) -> jax.Array:
        return self._combine([values[name] for name in self._names])


def named_sum(names: list[str]) -> Callable[..., jax.Array]:
    return ModelOfNamedInputs(names, lambda values: sum(values[1:], values[0]))


def negated_products(names: list[str]) -> Callable[..., jax.Array]:
    return ModelOfNamedInputs(
        names,
        lambda values: (
            -sum(
                (values[index] * values[index + 1] for index in range(2, len(values), 2)),
                values[0] * values[1],
            )
        ),
    )


def test_many_variables_that_do_not_matter_on_their_limits() -> None:
    # (x - 1/4)**2 does not depend on the twelve other variables, which start on their
    # lower limits with no slope and no curvature. Each may leave its limit without
    # changing the cost, so the point with x = 1/4 is a minimum.
    models: dict[str, Callable[..., jax.Array]] = {
        "cost": lambda lead, total: (lead - 0.25) ** 2 + 0.0 * total,
        "total": named_sum(IDLE_NAMES),
    }
    variables = {"lead": (-1.0, 1.0), **dict.fromkeys(IDLE_NAMES, (0.0, 1.0))}

    result = optimize(assemble(models), "cost", variables, start=dict.fromkeys(IDLE_NAMES, 0.0))

    assert result.converged
    assert_allclose(result.values["lead"], 0.25, rtol=1e-6)


def test_more_weakly_held_limits_than_can_be_verified() -> None:
    # The sum of -x y over six pairs, each with x between 0 and 1 and y between -1 and
    # 0, from the corner where all twelve are zero. As for one pair, that corner is a
    # minimum. But twelve limits hold there with no multiplier, more than the ten
    # whose combinations are all tried, and releasing all of them leaves directions of
    # negative curvature: the result says that it could not be verified.
    pairs = assemble({"cost": negated_products(IDLE_NAMES)})
    variables = {
        name: (0.0, 1.0) if index % 2 == 0 else (-1.0, 0.0) for index, name in enumerate(IDLE_NAMES)
    }

    result = optimize(pairs, "cost", variables, start=dict.fromkeys(IDLE_NAMES, 0.0))

    assert not result.converged
    assert "too many" in result.message


def test_a_constraint_out_of_reach_of_the_limits_is_reported() -> None:
    # x**2 with x between 0 and 1 cannot satisfy x >= 5: the closest point is the
    # upper limit, which no step improves on.
    parabola = assemble({"cost": lambda position: position**2, "copy": lambda position: position})

    result = optimize(
        parabola, "cost", {"position": (0.0, 1.0)}, constraints=[at_least("copy", 5.0)]
    )

    assert not result.converged
    assert_allclose(result.values["position"], 1.0, rtol=1e-9)
    assert "cannot all be met" in result.message
    assert result.multipliers == (0.0,)


@pytest.mark.parametrize("iteration_limit", [1, 2, 3, 5, 50])
def test_the_iteration_limit_covers_the_optimizer_and_the_refinement(iteration_limit: int) -> None:
    # The closest point to the origin on x + y >= 1, from an infeasible start: however
    # the iterations are shared between the optimizer and the refinement, their total
    # stays within the limit, and the result is converged only at the optimum (1/2, 1/2).
    result = optimize(
        PLANE,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[at_least("total", 1.0)],
        start={"first": 3.0, "second": -4.0},
        iteration_limit=iteration_limit,
    )

    assert result.iteration_count <= iteration_limit
    is_at_the_optimum = (
        abs(float(result.values["first"]) - 0.5) < 1e-6
        and abs(float(result.values["second"]) - 0.5) < 1e-6
    )
    assert is_at_the_optimum or not result.converged
    assert result.converged or "iteration limit" in result.message


@pytest.mark.parametrize(
    ("iteration_limit", "iteration_count", "is_converged"),
    [(500, 251, True), (7, 4, True), (5, 3, True), (4, 3, True), (1, 1, False)],
)
def test_the_refinement_is_left_iterations_where_the_optimizer_makes_no_progress(
    iteration_limit: int, iteration_count: int, is_converged: bool
) -> None:
    # Minimize x on the curve y - 3 d - d**2 / 2 = 1/5 and on the line y - 3.2 d = 1/5,
    # with d = x - 1/4 and both variables between 0 and 1. The two left sides differ by
    # d (1/5 - d / 2), so the curve and the line meet at d = 0, which is (1/4, 1/5),
    # and at d = 2/5, where y = 1.48 is beyond its limit: (1/4, 1/5) is the only
    # feasible point, and so the minimum. A bound of the curve raised by e moves that
    # point to d = 5 e, to first order, and a bound of the line raised by e moves it to
    # d = -5 e: the multipliers are 5 and -5.
    #
    # At the start, the middle of the limits, d = 1/4: the curve is 0.48125 below its
    # bound with the gradient (-3.25, 1), and the line 0.5 below its bound with the
    # gradient (-3.2, 1). The step that meets both to first order is (0.375, 1.7),
    # which ends at y = 2.2, outside the limits. SLSQP, as SciPy implements it, was
    # seen to move the point by 2e-5 in 500 iterations from there, and to use every
    # iteration it is given. It is given half of the limit, rounded down but at least
    # one, and the refinement, which brings the point to the constraints by another
    # method, needs one step of the rest. The iterations add up to that half and
    # one: 251 for a limit of 500, 4 for a limit of 7, and 3 for a limit of 5 as for
    # one of 4. With a limit of 1 SLSQP has its one iteration and the refinement has
    # none, so the point is still where SLSQP left it and the result is not converged.
    crossing = assemble(
        {
            "cost": lambda x: x,
            "curve": lambda x, y: y - 3.0 * (x - 0.25) - 0.5 * (x - 0.25) ** 2,
            "line": lambda x, y: y - 3.2 * (x - 0.25),
        }
    )

    result = optimize(
        crossing,
        "cost",
        {"x": (0.0, 1.0), "y": (0.0, 1.0)},
        constraints=[equal_to("curve", 0.2), equal_to("line", 0.2)],
        iteration_limit=iteration_limit,
    )

    assert result.converged == is_converged
    assert result.iteration_count == iteration_count
    if is_converged:
        assert_allclose(result.values["x"], 0.25, rtol=1e-9)
        assert_allclose(result.values["y"], 0.2, rtol=1e-9)
        assert_allclose(result.multipliers, [5.0, -5.0], rtol=1e-6)


def crossing_of_a_curve_and_a_line(cost: Callable[[jax.Array], jax.Array]) -> Assembly:
    """Assemble a cost of ``x`` with a curve and a line that meet at (1/4, 1/5) alone."""
    return assemble(
        {
            "cost": cost,
            "curve": lambda x, y: y - 3.0 * (x - 0.25) - 0.5 * (x - 0.25) ** 2,
            "line": lambda x, y: y - 3.2 * (x - 0.25),
        }
    )


CROSSING_VARIABLES = {"x": (0.0, 1.0), "y": (0.0, 1.0)}
CROSSING_CONSTRAINTS = [equal_to("curve", 0.2), equal_to("line", 0.2)]


@pytest.mark.parametrize("start", [{"x": 0.9, "y": 0.9}, {"x": 0.6, "y": 0.1}])
@pytest.mark.parametrize(("exponent", "multiplier"), [(1, 5.0), (2, 2.5)])
def test_a_feasible_point_is_looked_for_from_further_starts(
    start: dict[str, float], exponent: int, multiplier: float
) -> None:
    # The curve and the line of the test above, whose only feasible point is (1/4, 1/5),
    # from two other starts: the case of issue 53. From each, SLSQP ends on the limit
    # y = 1 near x = 0.656, and the search that brings a point back to the constraints
    # ends near (0.503, 1). That is a minimum of the sum of the squared violations on
    # the limit: on y = 1 the sum is (0.8 - 3 d - d**2 / 2)**2 + (0.8 - 3.2 d)**2, lowest
    # at d = 0.2529, where the two violations are 0.0092 and -0.0094 and add up to less
    # than zero, so that a larger y would lower the sum. The same search from other
    # starts reaches (1/4, 1/5), and both stages run again from there.
    #
    # The multipliers of the two bounds are 5 and -5 times the derivative of the cost
    # with respect to x there, as the test above derives for the cost x. For x**2 that
    # derivative is 1/2. Its gradient in the scaled variables is 1.8 at the start
    # (0.9, 0.9), 1.2 at (0.6, 0.1) and 0.5 at the feasible point, so that multipliers
    # converted with the scale of the first run would be 3.6 or 2.4 times too large.
    crossing = crossing_of_a_curve_and_a_line(lambda x: x**exponent)

    result = optimize(
        crossing, "cost", CROSSING_VARIABLES, constraints=CROSSING_CONSTRAINTS, start=start
    )

    assert result.converged
    assert_allclose(result.values["x"], 0.25, rtol=1e-9)
    assert_allclose(result.values["y"], 0.2, rtol=1e-9)
    assert_allclose(result.multipliers, [multiplier, -multiplier], rtol=1e-6)
    assert result.iteration_count <= 500


@pytest.mark.parametrize("iteration_limit", [1, 2, 3, 5, 20, 500])
def test_the_iteration_limit_holds_for_every_search_together(iteration_limit: int) -> None:
    # The case above from (0.9, 0.9). SLSQP uses every iteration that it is given there
    # and the refinement none, since it cannot bring the point back. The second run has
    # what is left of the limit, half of that again for SLSQP: the iterations of the two
    # runs together stay within the limit. With a limit of 1 the first run uses it, no
    # feasible point is looked for, and the message stays. With 2 the second run has one
    # iteration, which SLSQP uses at the feasible point without leaving it, and the
    # refinement, with no step, verifies the point.
    crossing = crossing_of_a_curve_and_a_line(lambda x: x)

    result = optimize(
        crossing,
        "cost",
        CROSSING_VARIABLES,
        constraints=CROSSING_CONSTRAINTS,
        start={"x": 0.9, "y": 0.9},
        iteration_limit=iteration_limit,
    )

    assert result.iteration_count <= iteration_limit
    assert result.converged == (iteration_limit > 1)
    if iteration_limit == 1:
        assert result.message == active_set.MESSAGE_INFEASIBLE
        assert result.values["y"] == 1.0


@pytest.mark.parametrize(
    ("first_count", "is_found", "run_count"),
    [(7, True, 2), (7, False, 1), (19, True, 2), (20, True, 1)],
)
def test_the_second_run_has_the_iterations_that_the_first_left(
    monkeypatch: pytest.MonkeyPatch, first_count: int, is_found: bool, run_count: int
) -> None:
    # The two stages are replaced by a record of what they are asked. The first run
    # uses 7, 19 or 20 of 20 iterations and ends without a feasible point. The second
    # is made if a feasible point is found and an iteration is left: it starts from
    # that point with the 13 iterations, or the one, that are left, and uses 1. The
    # result is then its refinement, with its scale, and the iterations of both runs.
    def ended(message: str) -> Refinement:
        return Refinement(np.zeros(2), np.zeros(0), np.zeros((0, 2)), False, 0, message)

    outcomes = [
        (3.0, first_count, ended(active_set.MESSAGE_INFEASIBLE)),
        (0.5, 1, ended(active_set.MESSAGE_LIMIT)),
    ]
    asked: list[tuple[list[float], int]] = []

    def two_stages(_: Any, point: NDArray[np.float64], limit: int) -> Any:
        asked.append((point.tolist(), limit))
        return outcomes[len(asked) - 1]

    def cost(point: jax.Array) -> jax.Array:
        return point[0]

    def no_margins(_: jax.Array) -> jax.Array:
        return jnp.zeros((0,))

    # The problem is handed on to the stages, which are replaced: nothing evaluates it.
    problem = ScaledProblem(
        objective_and_gradient=jax.value_and_grad(cost),
        objective_hessian=jax.hessian(cost),
        margins=no_margins,
        margins_jacobian=jax.jacfwd(no_margins),
        margins_hessian=jax.jacfwd(jax.jacfwd(no_margins)),
        is_equality=np.zeros(0, dtype=bool),
        offsets=np.zeros(2),
    )
    feasible = np.array([0.25, 0.2]) if is_found else None
    monkeypatch.setattr(optimization, "_two_stages", two_stages)
    monkeypatch.setattr(optimization, "_feasible_start", lambda *_: feasible)

    scale, iteration_count, refinement = _two_runs(problem, np.array([0.9, 0.9]), 20)

    assert asked[0] == ([0.9, 0.9], 20)
    assert asked[1:] == [([0.25, 0.2], 20 - first_count)][: run_count - 1]
    assert (scale, iteration_count) == [(3.0, first_count), (0.5, first_count + 1)][run_count - 1]
    assert refinement is outcomes[run_count - 1][2]


def test_a_run_that_does_not_end_off_the_constraints_is_not_made_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # A first run that ends for another reason is the result, and no feasible point is
    # looked for: the search for one is replaced by one that fails the test.
    def unexpected(*_: Any) -> None:
        raise AssertionError("a feasible point was looked for")

    monkeypatch.setattr(optimization, "_feasible_start", unexpected)

    result = optimize(
        PLANE, "squared_distance", PLANE_VARIABLES, constraints=[at_least("total", 1.0)]
    )

    assert result.converged


@pytest.mark.parametrize(
    ("start", "search_count"), [(None, 9), ({"first": 4.0, "second": -3.0}, 10)]
)
def test_a_problem_without_a_feasible_point_is_searched_from_every_further_start(
    monkeypatch: pytest.MonkeyPatch, start: dict[str, float] | None, search_count: int
) -> None:
    # x + y >= 1 and x + y <= 0 cannot both hold. A feasible point is looked for from the
    # start that was given, from the middle of the limits and from eight points of the
    # Halton sequence, which is ten searches, or nine where no start was given, since the
    # start is then the middle, exactly so between these limits of -5 and 5. None finds a
    # point, and the result is that of the first run: not converged, with the message
    # that the constraints cannot all be met.
    searched: list[NDArray[np.float64]] = []

    def recording(problem: ScaledProblem, point: NDArray[np.float64]) -> Any:
        searched.append(np.array(point))
        return active_set.feasible_point(problem, point)

    monkeypatch.setattr(optimization, "feasible_point", recording)
    constraints = [at_least("total", 1.0), at_most("total", 0.0)]
    first_start = np.array([0.5, 0.5] if start is None else [0.9, 0.2])

    result = optimize(
        PLANE, "squared_distance", PLANE_VARIABLES, constraints=constraints, start=start
    )

    assert not result.converged
    assert result.message == active_set.MESSAGE_INFEASIBLE
    assert len(searched) == search_count
    assert_allclose(searched[0], first_start, rtol=1e-15)
    assert_allclose(searched[search_count - 9], [0.5, 0.5], rtol=1e-15)
    assert_allclose(searched[-8:], _halton_points(8, 2), rtol=1e-15)


def test_the_first_points_of_the_halton_sequence() -> None:
    # The radical inverse of a whole number in a base has its digits in reverse order
    # behind the point (Halton 1960, equation (9), DOI 10.1007/BF01386213), and the
    # sequence begins with the number 1 (equation (11)). In base 2 the numbers 1 to
    # 8 are 1, 10, 11, 100, 101, 110, 111 and 1000, which give 0.1, 0.01, 0.11, 0.001,
    # 0.101, 0.011, 0.111 and 0.0001: 1/2, 1/4, 3/4, 1/8, 5/8, 3/8, 7/8 and 1/16. In
    # base 3 they are 1, 2, 10, 11, 12, 20, 21 and 22, which give 1/3, 2/3, 1/9, 4/9,
    # 7/9, 2/9, 5/9 and 8/9. In base 5 they are 1, 2, 3, 4, 10, 11, 12 and 13, which
    # give 1/5, 2/5, 3/5, 4/5, 1/25, 6/25, 11/25 and 16/25.
    halves = [1 / 2, 1 / 4, 3 / 4, 1 / 8, 5 / 8, 3 / 8, 7 / 8, 1 / 16]
    thirds = [1 / 3, 2 / 3, 1 / 9, 4 / 9, 7 / 9, 2 / 9, 5 / 9, 8 / 9]
    fifths = [1 / 5, 2 / 5, 3 / 5, 4 / 5, 1 / 25, 6 / 25, 11 / 25, 16 / 25]

    points = _halton_points(8, 3)

    assert_allclose(points, np.array([halves, thirds, fifths]).T, rtol=1e-15)


def test_the_first_primes() -> None:
    assert _first_primes(0) == []
    assert _first_primes(10) == [2, 3, 5, 7, 11, 13, 17, 19, 23, 29]


def test_a_further_start_is_tried_once() -> None:
    # With one variable the first point of the Halton sequence is 1/2, the middle of the
    # limits. A start in the middle is that point a third time. Each is listed once: the
    # start, and the seven other points of the sequence.
    in_the_middle = _further_starts(np.array([0.5]))
    elsewhere = _further_starts(np.array([0.9]))

    assert_allclose(
        np.concatenate(in_the_middle),
        [1 / 2, 1 / 4, 3 / 4, 1 / 8, 5 / 8, 3 / 8, 7 / 8, 1 / 16],
        rtol=1e-15,
    )
    assert_allclose(np.concatenate(elsewhere[:3]), [0.9, 0.5, 0.25], rtol=1e-15)
    assert len(elsewhere) == 9


def test_a_margin_that_is_not_finite_is_minus_infinity_for_the_optimizer() -> None:
    margins = _violated_where_undefined(
        lambda _: np.array([1.5, np.nan, np.inf, -np.inf, -2.0, 0.0])
    )

    for_the_optimizer = margins(np.zeros(1))

    assert for_the_optimizer.tolist() == [1.5, -np.inf, -np.inf, -np.inf, -2.0, 0.0]


@pytest.mark.parametrize("relation", [at_least, equal_to])
@pytest.mark.parametrize("level_place", [0.0, 0.1])
def test_a_search_steps_back_from_where_a_constraint_has_no_value(
    relation: Callable[[str, float], Constraint], level_place: float
) -> None:
    # Minimize (x - 5)**2 with x between 0 and 6 and room = 1 - (x - c)**2 at least 0, or
    # equal to 0, where the room has no value from x = 1.5 on: the case of issue 122, for
    # c = 0. The cost falls towards 5 and the room ends at x = c + 1, which is the
    # minimum, inside the domain of the room. A bound raised by e moves it to
    # c + sqrt(1 - e), which changes the cost by -e (c + 1 - 5) to first order: the
    # multiplier is 4 - c.
    #
    # From x = 0.1 the first step of SLSQP leads beyond x = 1.5. For c = 0.1 the room is
    # level at the start, so that as an inequality its constraint has no multiplier in
    # that step. SLSQP weighs a violation by the multipliers that the constraint has
    # had: a violation that is a large number then counts for nothing, and one that is
    # infinite does not. That case, of the four, is the one that -1e100 in the place of
    # minus infinity fails: the search then ends at x = 5.
    def room(x: jax.Array) -> jax.Array:
        return jnp.where(x < 1.5, 1.0 - (x - level_place) ** 2, jnp.nan)

    assembly = assemble({"room": room, "cost": lambda x: (x - 5.0) ** 2})

    result = optimize(
        assembly, "cost", {"x": (0.0, 6.0)}, constraints=[relation("room", 0.0)], start={"x": 0.1}
    )

    assert result.converged
    assert_allclose(result.values["x"], level_place + 1.0, rtol=1e-9)
    assert_allclose(result.multipliers, [4.0 - level_place], rtol=1e-6)


@pytest.mark.parametrize("relation", [at_least, at_most, equal_to])
@pytest.mark.parametrize("start", [1.5, 1.6, 3.0])
def test_a_start_where_a_constraint_has_no_value_is_returned_as_it_is(
    monkeypatch: pytest.MonkeyPatch, relation: Callable[[str, float], Constraint], start: float
) -> None:
    # log(1.5 - x) is minus infinity at x = 1.5 and has no value beyond, where its
    # derivative, -1 / (1.5 - x), is finite. From a start beyond, SLSQP would have a
    # violation without bound and a finite slope to go by: with an equality it was seen
    # to use every iteration that it was given and to move the start by 1e-7. It is not
    # run: the result is the start, with no iteration, and says that a quantity is not
    # finite.
    def unexpected(*_: Any) -> None:
        raise AssertionError("SLSQP was run")

    monkeypatch.setattr(optimization, "_run", unexpected)
    assembly = assemble({"room": lambda x: jnp.log(1.5 - x), "cost": lambda x: (x - 5.0) ** 2})

    result = optimize(
        assembly, "cost", {"x": (0.0, 6.0)}, constraints=[relation("room", 0.5)], start={"x": start}
    )

    assert not result.converged
    assert float(result.values["x"]) == start
    assert result.iteration_count == 0
    assert result.message == active_set.MESSAGE_NOT_FINITE


def test_a_search_can_still_end_past_an_edge_that_the_cost_falls_all_the_way_to() -> None:
    # Minimize (x - 5)**2 with room = 0.02 - (x - 1.6)**2 at least 0, where the room has
    # no value from x = 1.5 on. The room is positive from x = 1.459 to 1.741, so the cost
    # falls all the way to the edge, and the problem has no minimum where the room has a
    # value. SLSQP shortens a step that ends beyond the edge to a tenth, ten times, and
    # then takes it as it is: the search can end beyond the edge by 1e-10 of a step, and
    # a step is no longer than the limits of x are apart, which is 6. Wherever it ends, on
    # that side or on this one, the result is not converged.
    def room(x: jax.Array) -> jax.Array:
        return jnp.where(x < 1.5, 0.02 - (x - 1.6) ** 2, jnp.nan)

    assembly = assemble({"room": room, "cost": lambda x: (x - 5.0) ** 2})

    result = optimize(
        assembly, "cost", {"x": (0.0, 6.0)}, constraints=[at_least("room", 0.0)], start={"x": 1.499}
    )

    assert not result.converged
    assert 1.499 <= float(result.values["x"]) <= 1.5 + 6.0e-10


def test_the_message_says_why_the_optimization_stopped() -> None:
    converged = optimize(
        PLANE, "squared_distance", PLANE_VARIABLES, constraints=[at_least("total", 1.0)]
    )
    not_started = optimize(PLANE, "squared_distance", PLANE_VARIABLES, iteration_limit=0)
    undefined = optimize(
        assemble({"cost": lambda position: jnp.log(position)}), "cost", {"position": (-1.0, 1.0)}
    )

    assert "second-order conditions" in converged.message
    assert "no iteration" in not_started.message
    assert "not finite" in undefined.message


@pytest.mark.parametrize(
    ("variables", "start"),
    [
        ({"first": ("low", 5.0), "second": (-5.0, 5.0)}, None),
        ({"first": (-5.0, 5.0, 7.0), "second": (-5.0, 5.0)}, None),
        ({"first": -5.0, "second": (-5.0, 5.0)}, None),
        ({"first": (-5.0, np.inf), "second": (-5.0, 5.0)}, None),
        ({"first": (True, 5.0), "second": (-5.0, 5.0)}, None),
        ({"first": (-5.0, True), "second": (-5.0, 5.0)}, None),
        ({"first": (np.False_, 5.0), "second": (-5.0, 5.0)}, None),
        ({"first": (-5.0, 5.0j), "second": (-5.0, 5.0)}, None),
        ({"first": None, "second": (-5.0, 5.0)}, None),
        ({"first": [[-5.0, 5.0]], "second": (-5.0, 5.0)}, None),
        (PLANE_VARIABLES, {"first": "middle"}),
        (PLANE_VARIABLES, {"first": np.nan}),
        (PLANE_VARIABLES, {"first": True}),
        (PLANE_VARIABLES, {"first": np.True_}),
        (PLANE_VARIABLES, {"first": None}),
        (PLANE_VARIABLES, {"first": 1.0j}),
        (PLANE_VARIABLES, {"first": [1.0]}),
    ],
)
def test_limits_and_starts_that_are_not_numbers_are_refused(variables: Any, start: Any) -> None:
    with pytest.raises(ValueError, match="first"):
        optimize(PLANE, "squared_distance", variables, start=start)


def test_the_same_equality_given_twice() -> None:
    # Minimize (x - 0.3)**2 + (y - 0.9)**2 subject to x + y = b, given twice, with
    # b = 1. The optimum is the foot of the perpendicular from (0.3, 0.9) to the line:
    # x = 0.3 + (b - 1.2) / 2 = 0.2 and y = 0.8, where the cost is (b - 1.2)**2 / 2. Its
    # derivative when both bounds move together is b - 1.2 = -0.2, which the two
    # multipliers share.
    assembly = assemble(
        {"cost": lambda first, second: (first - 0.3) ** 2 + (second - 0.9) ** 2, "total": total}
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (-2.0, 2.0), "second": (-2.0, 2.0)},
        constraints=[equal_to("total", 1.0), equal_to("total", 1.0)],
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.2, rtol=1e-6)
    assert_allclose(result.values["second"], 0.8, rtol=1e-6)
    assert_allclose(sum(result.multipliers), -0.2, rtol=1e-6)


def test_a_model_whose_derivative_contradicts_its_values_does_not_converge() -> None:
    # The cost is -x, but its derivative is hidden from JAX except for a term that
    # makes it +1. The slope then points to the lower limit, where the cost is higher:
    # no step that way lowers it, and the start is not a minimum.
    misleading = assemble(
        {"cost": lambda position: position + jax.lax.stop_gradient(-2.0 * position)}
    )

    result = optimize(misleading, "cost", {"position": (0.0, 1.0)})

    assert not result.converged
    assert "no step" in result.message


def test_contradictory_constraints_are_reported_as_such() -> None:
    # x + y >= 1 and x + y <= 0 cannot both hold.
    result = optimize(
        PLANE,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[at_least("total", 1.0), at_most("total", 0.0)],
    )

    assert not result.converged
    assert "cannot all be met" in result.message


def test_a_constraint_that_touches_its_bound_without_binding() -> None:
    # Minimize -x between 0 and 1 subject to (x - 1/2)**2 >= 0, which every x
    # satisfies: the optimum is the upper limit, x = 1, and the constraint has no
    # effect on it. Its margin and its gradient both vanish at x = 1/2, on the way.
    assembly = assemble(
        {
            "cost": lambda position: -position,
            "offset_squared": lambda position: (position - 0.5) ** 2,
        }
    )

    for start_position in (0.1, 0.5, 0.9):
        result = optimize(
            assembly,
            "cost",
            {"position": (0.0, 1.0)},
            constraints=[at_least("offset_squared", 0.0)],
            start={"position": start_position},
        )

        assert result.converged
        assert_allclose(result.values["position"], 1.0, rtol=1e-12)
        assert_allclose(result.multipliers, [0.0], rtol=0.0, atol=1e-12)


def test_a_saddle_on_a_limit_near_where_the_optimizer_stops() -> None:
    # With a = tanh(x - 1/2), the cost a**2 - 4 a z = (a - 2 z)**2 - 4 z**2 has a
    # saddle at (1/2, 0), on the lower limit of z: it is -4 z**2 along a = 2 z. For
    # x > 1/2 it falls as z grows, so z = 1, and a**2 - 4 a then falls as a grows up
    # to 2, so x = 1: the minimum is (1, 1), where the cost is
    # tanh(1/2)**2 - 4 tanh(1/2).
    assembly = assemble(
        {
            "cost": lambda first, second: (
                jnp.tanh(first - 0.5) ** 2 - 4.0 * jnp.tanh(first - 0.5) * second
            )
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (0.0, 1.0), "second": (0.0, 1.0)},
        start={"first": 0.49, "second": 0.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], 1.0, rtol=1e-12)
    assert_allclose(result.values["second"], 1.0, rtol=1e-12)
    assert_allclose(result.values["cost"], np.tanh(0.5) ** 2 - 4.0 * np.tanh(0.5), rtol=1e-12)


def test_a_direction_along_which_nothing_changes_at_the_optimum() -> None:
    # Minimize 2xy + xw + y**2 - yz + 2yw - zw - 1.5x - 7y + 5z - 5w with every
    # variable between 0 and 1, subject to -2y - 2z = -3 and -2y + 2z - 2w >= 0. With
    # z = 3/2 - y the cost falls as y grows, up to y = z = 3/4 where the inequality
    # stops it, and rises with w, so w = 0. The cost is then -3/2 for every x, since
    # its derivative 2y + w - 3/2 with respect to x vanishes. Balancing the gradient
    # (0, 2x - 25/4, 17/4, x - 17/4) with the gradients (0, -2, -2, 0) and
    # (0, -2, 2, -2) of the constraints gives a multiplier of (1 - x) / 2 for the
    # equality and of (21/4 - x) / 2 for the inequality.
    assembly = assemble(
        {
            "cost": lambda first, second, third, fourth: (
                2.0 * first * second
                + first * fourth
                + second**2
                - second * third
                + 2.0 * second * fourth
                - third * fourth
                - 1.5 * first
                - 7.0 * second
                + 5.0 * third
                - 5.0 * fourth
            ),
            "sum": lambda second, third: -2.0 * second - 2.0 * third,
            "gap": lambda second, third, fourth: -2.0 * second + 2.0 * third - 2.0 * fourth,
        }
    )
    names = ("first", "second", "third", "fourth")

    result = optimize(
        assembly,
        "cost",
        dict.fromkeys(names, (0.0, 1.0)),
        constraints=[equal_to("sum", -3.0), at_least("gap", 0.0)],
    )

    assert result.converged
    assert result.iteration_count < 50
    assert_allclose(result.values["cost"], -1.5, rtol=1e-9)
    assert_allclose(result.values["second"], 0.75, rtol=1e-9)
    assert_allclose(result.values["third"], 0.75, rtol=1e-9)
    assert_allclose(result.values["fourth"], 0.0, rtol=0.0, atol=1e-9)
    level = float(result.values["first"])
    assert_allclose(result.multipliers, [(1.0 - level) / 2.0, (5.25 - level) / 2.0], rtol=1e-6)


def test_a_curved_constraint_that_meets_a_limit_at_the_optimum() -> None:
    # Minimize x - y**2 / 2 with x between 0 and 1 and y between -1 and 1, subject to
    # x - y**2 >= b with b = 0. Where the constraint holds the cost is at least
    # y**2 / 2, so the minimum is the origin, where the constraint and the lower limit
    # of x hold with equality and have the same gradient. For b > 0 the optimum is
    # (b, 0) with the cost b, a derivative of 1. For b < 0 it is x = 0 with
    # y**2 = -b and the cost b / 2, a derivative of 1/2.
    assembly = assemble(
        {
            "cost": lambda first, second: first - 0.5 * second**2,
            "gap": lambda first, second: first - second**2,
        }
    )

    for start in (None, {"first": 0.2, "second": 0.0}, {"first": 0.5, "second": 0.3}):
        result = optimize(
            assembly,
            "cost",
            {"first": (0.0, 1.0), "second": (-1.0, 1.0)},
            constraints=[at_least("gap", 0.0)],
            start=start,
        )

        assert result.converged
        assert_allclose(result.values["first"], 0.0, rtol=0.0, atol=1e-7)
        assert_allclose(result.values["second"], 0.0, rtol=0.0, atol=1e-6)
        assert 0.5 - 1e-6 <= result.multipliers[0] <= 1.0 + 1e-6


@pytest.mark.parametrize("steepness", [1.0, 1.0e6, 1.0e12])
def test_curved_constraints_beside_a_steep_variable_held_at_its_limit(steepness: float) -> None:
    # The weak part w(x, y) of the cost and the two curved constraints do not involve
    # s, which the steep term A (s - 3/2)**2 holds at its upper limit 1, so the
    # optimum is the same for every A. It is on the upper limit of y where the second
    # constraint q2 holds with equality: with y = 1,
    # 0.4571635 x**2 + 0.05160086 x - 0.4604185 = 0, so x = 0.948703. There
    # dw/dx = -0.335822 and dq2/dx = -0.919026, whose ratio 0.365411 is the
    # multiplier of q2; the pull dw/dy - 0.365411 dq2/dy = -0.768 keeps y on its
    # upper limit; and q1 = 0.4696 is above its bound, so its multiplier is zero.
    def weak(first: jax.Array, second: jax.Array) -> jax.Array:
        curved = 1.52183 * first**2 + 2.0 * 0.359242 * first * second - 1.21998 * second**2
        return 0.5 * curved - 2.13883 * first + 0.197986 * second

    def first_constraint(first: jax.Array, second: jax.Array) -> jax.Array:
        curved = 0.653677 * first**2 - 2.0 * 0.707736 * first * second + 0.00145862 * second**2
        return -0.852221 * first + 1.65464 * second + 0.5 * curved

    def second_constraint(first: jax.Array, second: jax.Array) -> jax.Array:
        curved = -0.914327 * first**2 + 2.0 * 0.00884164 * first * second + 0.449069 * second**2
        return -0.0604425 * first - 0.219023 * second + 0.5 * curved

    assembly = assemble(
        {
            "cost": lambda first, second, third: (
                steepness * (third - 1.5) ** 2 + weak(first, second)
            ),
            "q1": first_constraint,
            "q2": second_constraint,
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (0.0, 1.0), "second": (0.0, 1.0), "third": (0.0, 1.0)},
        constraints=[at_least("q1", 0.327948), at_least("q2", -0.454907)],
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.948703, rtol=1e-5)
    assert_allclose(result.values["second"], 1.0, rtol=1e-9)
    assert_allclose(result.values["third"], 1.0, rtol=1e-9)
    assert_allclose(result.multipliers, [0.0, 0.365411], rtol=1e-4, atol=1e-9)


@pytest.mark.parametrize("order", [("up", "down"), ("down", "up")])
def test_two_curved_constraints_with_the_same_gradient_at_the_optimum(
    order: tuple[str, str],
) -> None:
    # Minimize y subject to y - x**2 >= b1 and y + x**2 >= b2 with b1 = b2 = 0. The
    # first alone gives y >= x**2 >= 0, so the minimum is the origin, where both hold
    # with equality and have the gradient (0, 1). With b1 >= b2 the optimum is y = b1.
    # With b2 > b1 it is y = (b1 + b2) / 2 at x**2 = (b2 - b1) / 2. So the derivative
    # with respect to b1 is 1 or 1/2, and with respect to b2 it is 0 or 1/2.
    assembly = assemble(
        {
            "cost": lambda second: second,
            "up": lambda first, second: second - first**2,
            "down": lambda first, second: second + first**2,
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (-1.0, 1.0), "second": (-1.0, 1.0)},
        constraints=[at_least(name, 0.0) for name in order],
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.0, rtol=0.0, atol=1e-6)
    assert_allclose(result.values["second"], 0.0, rtol=0.0, atol=1e-9)
    multipliers = dict(zip(order, result.multipliers, strict=True))
    assert 0.5 - 1e-9 <= multipliers["up"] <= 1.0 + 1e-9
    assert -1e-9 <= multipliers["down"] <= 0.5 + 1e-9


def test_a_minimum_a_hair_from_a_corner_is_kept() -> None:
    # x z with both variables between 0 and 1 is nowhere negative and vanishes on both
    # lower limits, so (1e-8, 0) is a minimum, like every point of those limits.
    assembly = assemble({"cost": lambda first, second: first * second})

    result = optimize(
        assembly,
        "cost",
        {"first": (0.0, 1.0), "second": (0.0, 1.0)},
        start={"first": 1.0e-8, "second": 0.0},
    )

    assert result.converged
    assert result.iteration_count < 10
    assert_allclose(result.values["cost"], 0.0, rtol=0.0, atol=1e-15)


def test_a_level_stretch_is_followed_to_where_a_limit_lets_go() -> None:
    # y (3/4 - x) with both variables between 0 and 1, from (0.7, 0). On the lower
    # limit of y the cost is zero for every x, and for x < 3/4 it rises with y: the
    # start is a minimum of a kind, with a level stretch along x. But beyond x = 3/4
    # the cost falls as y grows, down to -1/4 at (1, 1), which is the lowest value
    # on the square.
    assembly = assemble({"cost": lambda first, second: second * (0.75 - first)})

    result = optimize(
        assembly,
        "cost",
        {"first": (0.0, 1.0), "second": (0.0, 1.0)},
        start={"first": 0.7, "second": 0.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], 1.0, rtol=1e-12)
    assert_allclose(result.values["second"], 1.0, rtol=1e-12)
    assert_allclose(result.values["cost"], -0.25, rtol=1e-12)


@pytest.mark.parametrize(
    "start", [{"x": 0.8, "y": 0.64, "z": 0.5}, {"x": 0.5, "y": 0.25, "z": 0.9}, None]
)
def test_an_inequality_that_an_equality_only_lets_touch(start: dict[str, float] | None) -> None:
    # Minimize x + (z - 0.3)**2 subject to y = x**2 and y >= 0, with x between -1 and
    # 1. On the parabola y is never negative, so the inequality restricts nothing: x
    # falls to its lower limit -1, where y = 1, and z = 0.3, for a cost of -1. Moving
    # either bound changes y alone, which the cost does not depend on: both
    # multipliers are zero. From x > 0 the way there passes x = 0, where the parabola
    # touches y = 0 and the two constraints have the same gradient.
    assembly = assemble(
        {
            "cost": lambda x, z: x + (z - 0.3) ** 2,
            "curve": lambda x, y: y - x**2,
            "height": lambda y: y,
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"x": (-1.0, 1.0), "y": (-1.0, 2.0), "z": (0.0, 1.0)},
        constraints=[equal_to("curve", 0.0), at_least("height", 0.0)],
        start=start,
    )

    assert result.converged
    assert_allclose(result.values["x"], -1.0, rtol=1e-12)
    assert_allclose(result.values["y"], 1.0, rtol=1e-9)
    assert_allclose(result.values["z"], 0.3, rtol=1e-6)
    assert_allclose(result.values["cost"], -1.0, rtol=1e-12)
    assert_allclose(result.multipliers, [0.0, 0.0], rtol=0.0, atol=1e-9)


@pytest.mark.parametrize(
    "start", [None, {"first": 0.9, "second": 300.0}, {"first": 0.2, "second": -1500.0}]
)
def test_a_curved_constraint_over_limits_far_wider_than_its_bound(
    start: dict[str, float] | None,
) -> None:
    # Minimize x subject to x - y**2 >= b with b = 1/2 and y between -2000 and 2000.
    # Then x >= b + y**2 >= b, with equality at y = 0: the optimum is (b, 0), where
    # the cost is b, so its derivative with respect to the bound is 1. Over limits
    # this wide the second derivative of the constraint, in the variables scaled to
    # their limits, is millions of times its gradient.
    assembly = assemble(
        {"cost": lambda first: first, "gap": lambda first, second: first - second**2}
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (0.0, 1.0), "second": (-2000.0, 2000.0)},
        constraints=[at_least("gap", 0.5)],
        start=start,
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.5, rtol=1e-9)
    assert_allclose(result.values["second"], 0.0, rtol=0.0, atol=1e-3)
    assert_allclose(result.multipliers, [1.0], rtol=1e-9)


@pytest.mark.parametrize("start", [None, {"x": 0.1, "y": 0.1}, {"x": -2.0, "y": -2.0 + 1.0e-12}])
def test_a_start_that_almost_meets_an_equality_with_a_bound_of_zero(
    start: dict[str, float] | None,
) -> None:
    # Minimize (x - 1)**2 + (y - 2)**2 subject to y - x = b with b = 0. On that line
    # the cost is (x - 1)**2 + (x + b - 2)**2, smallest at x = (3 - b) / 2, where it
    # is (1 - b)**2 / 2: the optimum is x = y = 3/2 with a cost of 1/2, whose
    # derivative with respect to the bound is b - 1 = -1. A start on the line, or a
    # rounding error from it, gives the constrained quantity no size to scale by.
    assembly = assemble(
        {"cost": lambda x, y: (x - 1.0) ** 2 + (y - 2.0) ** 2, "gap": lambda x, y: y - x}
    )

    result = optimize(
        assembly,
        "cost",
        {"x": (-5.0, 5.0), "y": (-3.0, 7.0)},
        constraints=[equal_to("gap", 0.0)],
        start=start,
    )

    assert result.converged
    assert_allclose(result.values["x"], 1.5, rtol=1e-7)
    assert_allclose(result.values["y"], 1.5, rtol=1e-7)
    assert_allclose(result.values["cost"], 0.5, rtol=1e-9)
    assert_allclose(result.multipliers, [-1.0], rtol=1e-6)


def test_the_same_curved_equality_given_twice() -> None:
    # Minimize x + y subject to x**2 + y**2 = b, given twice, with b = 2. On that
    # circle x + y is smallest where x = y = -sqrt(b / 2) = -1, and is -sqrt(2 b)
    # there. Its derivative when both bounds move together is -1 / sqrt(2 b) = -1/2,
    # which the two multipliers share.
    assembly = assemble({"cost": lambda x, y: x + y, "radius_squared": lambda x, y: x**2 + y**2})

    result = optimize(
        assembly,
        "cost",
        {"x": (-5.0, 5.0), "y": (-5.0, 5.0)},
        constraints=[equal_to("radius_squared", 2.0), equal_to("radius_squared", 2.0)],
        start={"x": 1.0, "y": 0.5},
    )

    assert result.converged
    assert_allclose(result.values["x"], -1.0, rtol=1e-7)
    assert_allclose(result.values["y"], -1.0, rtol=1e-7)
    assert_allclose(sum(result.multipliers), -0.5, rtol=1e-7)


def test_a_stretch_that_is_level_only_to_second_order_is_not_followed() -> None:
    # y (3/4 - x) + (x - 0.7)**4 with both variables between 0 and 1, from (0.7, 0).
    # Neither term can be negative near the start, where both vanish: it is a
    # minimum, with a cost of zero. Along x the cost has neither slope nor curvature
    # there, and the limit of y would stop holding the point at x = 3/4, as for the
    # level stretch above. But the cost at (3/4, 0) is 0.05**4, not zero: the stretch
    # is level to second order only, and the move along it is not taken.
    assembly = assemble(
        {"cost": lambda first, second: second * (0.75 - first) + (first - 0.7) ** 4}
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (0.0, 1.0), "second": (0.0, 1.0)},
        start={"first": 0.7, "second": 0.0},
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.7, rtol=1e-12)
    assert_allclose(result.values["second"], 0.0, rtol=0.0, atol=1e-15)
    assert_allclose(result.values["cost"], 0.0, rtol=0.0, atol=1e-15)


@pytest.mark.parametrize("curve_bound", [equal_to, at_least])
def test_a_constraint_that_only_a_variable_held_at_its_limit_can_change(
    curve_bound: Callable[[str, float], Constraint],
) -> None:
    # With u = (x - 100) / 0.01 and v = (y - 2) / 0.01, both between 0 and 1, minimize
    # 2 u**2 - v**2 - u - 2 v subject to (u - 1) (v + 1.75) >= 0 and, with
    # w = v - 0.75, to -2 u**2 - 3 u w - w**2 - 2 w = b, where b = -1/4. The first
    # constraint asks for u >= 1, so u is at its upper limit, and the second is then
    # w**2 + 5 w + 2 + b = 0, whose root within the limits is w = (-5 + sqrt(18)) / 2
    # for b = -1/4. With u = 1 the cost changes with v at the rate -2 v - 2 and w
    # with b at the rate -1 / (2 w + 5), so the derivative of the optimal cost with
    # respect to b is (2 v + 2) / (2 w + 5) = 1 - 1 / (2 sqrt(2)). At the optimum the
    # first constraint does not change with v at all, and the offset of x leaves its
    # computed derivative a rounding error instead of zero.
    #
    # Asking only that the second quantity be at least b gives w**2 + 5 w + 2 + b <= 0,
    # which holds below that root. The cost falls as v grows, so the root is the
    # optimum again, with the same multiplier. Both constraints are then
    # inequalities, and the one whose derivative is a rounding error comes first.
    def from_lower(first: jax.Array) -> jax.Array:
        return (first - 100.0) / 0.01

    def above_centre(second: jax.Array) -> jax.Array:
        return (second - 2.0) / 0.01 - 0.75

    assembly = assemble(
        {
            "cost": lambda first, second: (
                2.0 * from_lower(first) ** 2
                - (above_centre(second) + 0.75) ** 2
                - from_lower(first)
                - 2.0 * (above_centre(second) + 0.75)
            ),
            "gate": lambda first, second: (from_lower(first) - 1.0) * (above_centre(second) + 2.5),
            "curve": lambda first, second: (
                -2.0 * from_lower(first) ** 2
                - 3.0 * from_lower(first) * above_centre(second)
                - above_centre(second) ** 2
                - 2.0 * above_centre(second)
            ),
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (100.0, 100.01), "second": (2.0, 2.01)},
        constraints=[at_least("gate", 0.0), curve_bound("curve", -0.25)],
    )

    root = (-5.0 + np.sqrt(18.0)) / 2.0
    assert result.converged
    assert_allclose(result.values["first"], 100.01, rtol=1e-14)
    assert_allclose(result.values["second"], 2.0 + 0.01 * (0.75 + root), rtol=1e-12)
    assert result.multipliers[0] >= 0.0
    assert_allclose(result.multipliers[1], 1.0 - 1.0 / (2.0 * np.sqrt(2.0)), rtol=1e-9)


@pytest.mark.parametrize("ring_bound", [equal_to, at_most])
def test_a_start_at_a_stationary_point_of_a_constraint_with_a_bound_of_zero(
    ring_bound: Callable[[str, float], Constraint],
) -> None:
    # Minimize x + y on the circle (x - 0.1)**2 + (y - 0.1)**2 - r**2 = b, with
    # r = 0.05 and b = 0, or inside it. The lowest point is at 45 degrees below the
    # centre, x = y = 0.1 - sqrt((r**2 + b) / 2), where the cost is
    # 0.2 - sqrt(2 (r**2 + b)): its derivative with respect to b is
    # -1 / sqrt(2 r**2) = -10 sqrt(2). The default start, the middle of the limits,
    # is the centre of the circle: the constrained quantity is stationary there, and
    # its change across the limits, to first order, is a rounding error.
    assembly = assemble(
        {
            "cost": lambda x, y: x + y,
            "ring": lambda x, y: (x - 0.1) ** 2 + (y - 0.1) ** 2 - 0.05**2,
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"x": (-0.9, 1.1), "y": (-0.9, 1.1)},
        constraints=[ring_bound("ring", 0.0)],
    )

    lowest = 0.1 - 0.05 / np.sqrt(2.0)
    assert result.converged
    assert_allclose(result.values["x"], lowest, rtol=1e-6)
    assert_allclose(result.values["y"], lowest, rtol=1e-6)
    assert_allclose(result.multipliers, [-10.0 * np.sqrt(2.0)], rtol=1e-6)


def test_the_scale_of_a_constraint() -> None:
    # The scale is the size of the bound if that is a number other than zero. A bound
    # of zero, or another quantity, has none: the scale is then the size of the
    # margin around the start, or failing that the size of the constrained quantity
    # there, or 1.
    quantities = {"height": jnp.asarray(-4.0), "width": jnp.asarray(0.0)}

    assert_allclose(_constraint_scale(at_least("height", 5.0), quantities, 123.0), 5.0, rtol=1e-12)
    assert_allclose(
        _constraint_scale(at_most("height", -3.0e-4), quantities, 123.0), 3.0e-4, rtol=1e-12
    )
    assert_allclose(_constraint_scale(equal_to("height", 0.0), quantities, 7.0), 7.0, rtol=1e-12)
    assert_allclose(
        _constraint_scale(at_least("height", "width"), quantities, 0.25), 0.25, rtol=1e-12
    )
    assert_allclose(_constraint_scale(equal_to("height", 0.0), quantities, 0.0), 4.0, rtol=1e-12)
    assert_allclose(_constraint_scale(equal_to("height", 0.0), quantities, np.nan), 4.0, rtol=1e-12)
    assert_allclose(_constraint_scale(equal_to("width", 0.0), quantities, np.inf), 1.0, rtol=1e-12)


def test_the_size_of_a_margin_around_a_point() -> None:
    # At (1/2, 1/2) the first margin, u0 - 3 u1 + 1, is zero and changes by 1 and by
    # -3 across the limits: its size is 3. The second, the squared distance to that
    # point less 0.01, is -0.01 there and stationary: its size is 0.01.
    def margins(point: jax.Array) -> jax.Array:
        return jnp.stack(
            [
                point[0] - 3.0 * point[1] + 1.0,
                (point[0] - 0.5) ** 2 + (point[1] - 0.5) ** 2 - 0.01,
            ]
        )

    sizes = _margin_sizes(margins, jnp.array([0.5, 0.5]))

    assert_allclose(sizes, [3.0, 0.01], rtol=1e-12)


@pytest.mark.parametrize("bending", [1.0, 0.01])
@pytest.mark.parametrize("gap", [5.0e-8, 2.0e-8])
def test_a_constraint_that_cuts_a_corner_of_the_limits_within_tolerance(
    bending: float, gap: float
) -> None:
    # Minimize -c (x - y)**2 - (x + y) subject to x + y <= b, with b = 2 - gap, and
    # both variables between 0 and 1. On the line x + y = b the cost is
    # -c (x - y)**2 - b, largest in the middle and smallest at its two ends,
    # (1 - gap, 1) and (1, 1 - gap), where it is -c gap**2 - b. As b moves, an end
    # moves along its limit and the cost there is -c (b - 2)**2 - b, whose
    # derivative is 2 c gap - 1. Each end is within the tolerance on a step of the
    # corner (1, 1), and of the other end.
    assembly = assemble(
        {
            "cost": lambda x, y: -bending * (x - y) ** 2 - (x + y),
            "total": lambda x, y: x + y,
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"x": (0.0, 1.0), "y": (0.0, 1.0)},
        constraints=[at_most("total", 2.0 - gap)],
    )

    assert result.converged
    ends = sorted([float(result.values["x"]), float(result.values["y"])])
    assert_allclose(ends, [1.0 - gap, 1.0], rtol=1e-12)
    assert_allclose(result.multipliers, [2.0 * bending * gap - 1.0], rtol=1e-9)


GRID_TARGET = jnp.array([[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
GRID = assemble(
    {
        "cost": lambda grid: jnp.sum((grid - GRID_TARGET) ** 2),
        "total": lambda grid: jnp.sum(grid),
    }
)


def test_a_variable_may_be_an_array() -> None:
    # Minimize the sum of (x - t)**2 over the six entries of a 2 by 3 array subject to
    # sum(x) <= c, with sum(t) = 2.1 and c = 1.8. The Lagrange condition
    # 2 (x - t) = -m for every entry gives x = t - m / 2, and the six of them add up
    # to c for m = (2.1 - c) / 3 = 0.1: every entry is 0.05 below its target and the
    # cost is 6 * 0.05**2 = 0.015. As a function of the bound the cost is
    # (2.1 - c)**2 / 6, whose derivative is -(2.1 - c) / 3 = -0.1.
    result = optimize(
        GRID,
        "cost",
        {"grid": (np.full((2, 3), -1.0), np.full((2, 3), 2.0))},
        constraints=[at_most("total", 1.8)],
    )

    assert result.converged
    assert result.values["grid"].shape == (2, 3)
    assert_allclose(result.values["grid"], np.asarray(GRID_TARGET) - 0.05, rtol=1e-6)
    assert_allclose(result.values["cost"], 0.015, rtol=1e-6)
    assert_allclose(result.multipliers, [-0.1], rtol=1e-6)


@pytest.mark.parametrize(
    ("limits", "start"),
    [
        ((np.full((2, 3), -1.0), 2.0), None),
        ((-1.0, np.full((2, 3), 2.0)), None),
        ((np.full((1, 3), -1.0), np.full((2, 1), 2.0)), {"grid": 0.3}),
        ((np.full((2, 3), -1.0), 2.0), {"grid": np.array([0.1, 0.9, -0.5])}),
        (np.array([[-1.0] * 3, [2.0] * 3])[:, None, :] * np.ones((2, 2, 3)), None),
    ],
)
def test_the_shape_of_a_variable_is_that_to_which_its_limits_broadcast(
    limits: Any, start: dict[str, Any] | None
) -> None:
    # The problem of `test_a_variable_may_be_an_array`, with the shape of the variable
    # given by one limit, by two limits that broadcast, with a start that broadcasts
    # to it, and by one array whose two rows are the limits.
    result = optimize(
        GRID, "cost", {"grid": limits}, constraints=[at_most("total", 1.8)], start=start
    )

    assert result.converged
    assert_allclose(result.values["grid"], np.asarray(GRID_TARGET) - 0.05, rtol=1e-6)


def test_an_entry_whose_limits_are_equal_is_held() -> None:
    # The same problem with the first entry held at 0.5 by equal limits, where its
    # target is 0.1. The other five are each m / 2 below their targets, which add up
    # to 2.0, and the six add up to c = 1.8 for 0.5 + 2.0 - 5 m / 2 = 1.8: m = 0.28.
    # The cost is (0.5 - 0.1)**2 + 5 * 0.14**2 = 0.258. As a function of the bound it
    # is 0.16 + (2.5 - c)**2 / 5, whose derivative is -2 (2.5 - c) / 5 = -0.28.
    lower = np.full((2, 3), -1.0)
    upper = np.full((2, 3), 2.0)
    lower[0, 0] = upper[0, 0] = 0.5
    expected = np.asarray(GRID_TARGET) - 0.14
    expected[0, 0] = 0.5

    result = optimize(GRID, "cost", {"grid": (lower, upper)}, constraints=[at_most("total", 1.8)])

    assert result.converged
    assert float(result.values["grid"][0, 0]) == 0.5
    assert_allclose(result.values["grid"], expected, rtol=1e-6)
    assert_allclose(result.values["cost"], 0.258, rtol=1e-6)
    assert_allclose(result.multipliers, [-0.28], rtol=1e-6)


def test_a_scalar_whose_limits_are_equal_is_held() -> None:
    # Minimize x**2 + y**2 subject to x + y >= 1 with x held at 0.8 by equal limits:
    # y = 0.2 meets the constraint, and the cost is 0.64 + 0.04 = 0.68. With the
    # bound at b the cost is 0.64 + (b - 0.8)**2, whose derivative is 2 (b - 0.8) = 0.4.
    result = optimize(
        PLANE,
        "squared_distance",
        {"first": (0.8, 0.8), "second": (-5.0, 5.0)},
        constraints=[at_least("total", 1.0)],
    )

    assert result.converged
    assert float(result.values["first"]) == 0.8
    assert_allclose(result.values["second"], 0.2, rtol=1e-6)
    assert_allclose(result.values["squared_distance"], 0.68, rtol=1e-6)
    assert_allclose(result.multipliers, [0.4], rtol=1e-6)


def test_arrays_may_be_fixed_and_started() -> None:
    # Minimize the sum of (x - t)**2 with the target t a fixed input of the shape of
    # x, from a start given for every entry: the minimum is x = t.
    assembly = assemble({"cost": lambda grid, target: jnp.sum((grid - target) ** 2)})
    target = np.array([[0.3, -0.2], [0.1, 0.7]])

    result = optimize(
        assembly,
        "cost",
        {"grid": (np.full((2, 2), -1.0), np.full((2, 2), 1.0))},
        fixed={"target": target},
        start={"grid": np.array([[0.9, 0.9], [-0.9, -0.9]])},
    )

    assert result.converged
    assert_allclose(result.values["grid"], target, rtol=1e-6)
    assert_allclose(result.values["target"], target, rtol=0.0, atol=0.0)


MANY_COUNT = 40
MANY_WEIGHTS = jnp.asarray(1.0 + 0.25 * np.arange(MANY_COUNT))
MANY_TARGET = jnp.asarray(np.linspace(-0.4, 0.4, MANY_COUNT))
MANY = assemble(
    {
        "cost": lambda row: jnp.sum(MANY_WEIGHTS * (row - MANY_TARGET) ** 2),
        "total": lambda row: jnp.sum(row),
    }
)


def test_more_variables_than_the_forward_mode_is_kept_for() -> None:
    # Minimize sum(w (x - t)**2) over 40 variables subject to sum(x) >= c. The targets
    # add up to zero, so with c = 2 the constraint holds with equality. The Lagrange
    # condition 2 w (x - t) = m gives x = t + m / (2 w), and the sum is c for
    # m = c / sum(1 / (2 w)). The cost is then m**2 sum(1 / (4 w)) = c m / 2, and its
    # derivative with respect to the bound is m.
    weights = np.asarray(MANY_WEIGHTS)
    multiplier = 2.0 / np.sum(0.5 / weights)
    expected = np.asarray(MANY_TARGET) + 0.5 * multiplier / weights

    result = optimize(
        MANY,
        "cost",
        {"row": (np.full(MANY_COUNT, -3.0), np.full(MANY_COUNT, 3.0))},
        constraints=[at_least("total", 2.0)],
    )

    assert result.converged
    assert_allclose(result.values["row"], expected, rtol=1e-6)
    assert_allclose(result.values["cost"], multiplier, rtol=1e-6)
    assert_allclose(result.multipliers, [multiplier], rtol=1e-6)


def test_many_variables_without_a_constraint() -> None:
    # The same cost without the constraint has its minimum at the targets.
    result = optimize(MANY, "cost", {"row": (np.full(MANY_COUNT, -3.0), np.full(MANY_COUNT, 3.0))})

    assert result.converged
    assert_allclose(result.values["row"], MANY_TARGET, rtol=0.0, atol=1e-6)


def ball_problem(variable_count: int) -> tuple[Assembly, dict[str, tuple[Any, Any]]]:
    """The cost, the constrained quantity and the limits of the ball of the tests below."""
    ball = assemble(
        {
            "cost": lambda row: jnp.sum((row - 0.5) ** 2),
            "squared_norm": lambda row: jnp.sum(row**2),
        }
    )
    return ball, {"row": (np.full(variable_count, -1.0), np.full(variable_count, 1.0))}


@pytest.mark.parametrize("variable_count", [32, 33])
def test_the_second_derivatives_are_the_same_either_side_of_the_change_of_mode(
    variable_count: int,
) -> None:
    # Up to 32 variables the second derivatives of the constraints are taken forward
    # over forward, and beyond that forward over reverse in batches of 8, so that 33
    # variables need four batches and a fifth of one. Minimize sum((x - 1/2)**2) subject to
    # sum(x**2) <= r**2 with r**2 = n / 16: the ball of radius r stops the point on the
    # way to the target, at x = 1/4 in every variable, where the cost is n / 16. With
    # the bound at q the point is at distance sqrt(q) along the diagonal and the cost
    # is (sqrt(n) / 2 - sqrt(q))**2, whose derivative is 1 - sqrt(n / q) / 2 = -1.
    squared_radius = variable_count / 16.0
    ball, variables = ball_problem(variable_count)

    result = optimize(
        ball, "cost", variables, constraints=[at_most("squared_norm", squared_radius)]
    )

    assert result.converged
    assert_allclose(result.values["row"], np.full(variable_count, 0.25), rtol=1e-6)
    assert_allclose(result.values["cost"], variable_count / 16.0, rtol=1e-6)
    assert_allclose(result.multipliers, [-1.0], rtol=1e-6)


@pytest.mark.parametrize(
    ("variables", "start", "message"),
    [
        ({"grid": (np.zeros(2), np.ones(3))}, None, "grid"),
        ({"grid": (np.zeros((2, 3)), np.array([[1.0, 1.0, 1.0], [1.0, -1.0, 1.0]]))}, None, "grid"),
        (
            {"grid": (np.zeros((2, 3)), np.array([[1.0, 1.0, np.inf], [1.0, 1.0, 1.0]]))},
            None,
            "grid",
        ),
        ({"grid": (np.zeros((2, 3)), np.ones((2, 3), dtype=bool))}, None, "grid"),
        ({"grid": (np.zeros((2, 3)), np.ones((2, 3)))}, {"grid": np.full((2, 3), 2.0)}, "grid"),
        ({"grid": (np.zeros((2, 3)), np.ones((2, 3)))}, {"grid": np.full((3, 2), 0.5)}, "grid"),
        ({"grid": (np.zeros((2, 3)), np.ones((2, 3)))}, {"grid": np.full((2, 3), np.nan)}, "grid"),
        ({"grid": (0.0, 1.0)}, {"grid": np.full((2, 3), 0.5)}, "grid"),
        ({"grid": np.asarray(0.5)}, None, "grid"),
        ({"grid": jnp.asarray(0.5)}, None, "grid"),
        ({"grid": (np.full((2, 3), 0.25), np.full((2, 3), 0.25))}, None, "variable"),
    ],
)
def test_limits_and_starts_of_an_array_that_do_not_fit_are_refused(
    variables: Any, start: Any, message: str
) -> None:
    with pytest.raises(ValueError, match=message):
        optimize(GRID, "cost", variables, start=start)


def test_a_start_must_be_on_a_held_entry() -> None:
    # An entry that is held has one value, and a start elsewhere is outside its limits.
    with pytest.raises(ValueError, match="first"):
        optimize(
            PLANE,
            "squared_distance",
            {"first": (0.8, 0.8), "second": (-5.0, 5.0)},
            start={"first": 0.7},
        )


def test_constraints_read_one_evaluation_at_each_point() -> None:
    # The optimizer asks for each constraint in turn at the same point. The values of
    # all of them are computed once for a point, and again only for another point.
    calls = []

    def every_margin(point: jax.Array) -> jax.Array:
        calls.append(np.asarray(point).copy())
        return jnp.stack([point[0] + point[1], point[0] - point[1]])

    remembered = _remember_last(every_margin)
    here, there = np.array([0.25, 0.5]), np.array([0.25, 0.75])

    values = [remembered(here), remembered(here), remembered(there), remembered(here)]

    assert_allclose(values[0], [0.75, -0.25], rtol=1e-15)
    assert_allclose(values[1], [0.75, -0.25], rtol=1e-15)
    assert_allclose(values[2], [1.0, -0.5], rtol=1e-15)
    assert_allclose(values[3], [0.75, -0.25], rtol=1e-15)
    assert len(calls) == 3


def test_the_range_of_a_multiplier_that_is_unique_is_the_multiplier() -> None:
    # The half-plane problem has one constraint with a gradient that nothing else
    # shares, and the problem of two bounds one that is inactive: each multiplier is
    # the only one, and the two ends of its range are that number.
    half_plane = optimize(
        PLANE, "squared_distance", PLANE_VARIABLES, constraints=[at_least("total", 1.0)]
    )
    inactive = optimize(
        PLANE,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[at_least("total", 1.0), at_most("total", 3.0)],
    )

    assert half_plane.converged
    assert half_plane.multiplier_ranges == ((half_plane.multipliers[0],) * 2,)
    assert_allclose(half_plane.multipliers, [1.0], rtol=1e-6)
    assert inactive.converged
    assert inactive.multiplier_ranges == ((inactive.multipliers[0],) * 2, (0.0, 0.0))


def test_the_range_of_a_multiplier_through_a_corner_of_the_limits() -> None:
    # The problem of `test_multiplier_of_a_constraint_through_a_corner_of_the_limits`:
    # at the corner (1, 1) the gradient of the cost, (-1, 1/2), is m (-1, 1) for the
    # constraint plus what the two upper limits hold, (m - 1, 1/2 - m), neither of
    # which may be positive. So m is anything from 1/2 to 1: the two derivatives of
    # the cost with respect to the bound, on its two sides.
    assembly = assemble(
        {
            "cost": lambda first, second: -first + 0.5 * second,
            "gap": lambda first, second: second - first,
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (0.0, 1.0), "second": (0.0, 1.0)},
        constraints=[at_least("gap", 0.0)],
    )

    assert result.converged
    assert_allclose(result.multiplier_ranges, [(0.5, 1.0)], rtol=1e-9)


@pytest.mark.parametrize("is_upper_first", [True, False])
def test_the_ranges_of_two_inequalities_that_pin_a_variable(is_upper_first: bool) -> None:
    # The problem of `test_multipliers_of_two_inequalities_that_pin_a_variable`:
    # the gradient of the cost, 1, is that of x >= 1/2 times l less that of x <= 1/2
    # times u, with neither negative: l = 1 + u for any u from zero on. The multiplier
    # of the lower bound is 1 or more, and that of the upper bound, the derivative
    # with respect to a bound that is an upper one, is zero or less. Neither has an end.
    line = assemble({"cost": lambda position: position, "copy": lambda position: position})
    lower, upper = at_least("copy", 0.5), at_most("copy", 0.5)

    result = optimize(
        line,
        "cost",
        {"position": (0.0, 1.0)},
        constraints=[upper, lower] if is_upper_first else [lower, upper],
        start={"position": 0.5},
    )

    ranges = result.multiplier_ranges if is_upper_first else result.multiplier_ranges[::-1]
    assert result.converged
    assert ranges[0][0] == -np.inf
    assert_allclose(ranges[0][1], 0.0, rtol=0.0, atol=1e-9)
    assert_allclose(ranges[1][0], 1.0, rtol=1e-9)
    assert ranges[1][1] == np.inf


def test_the_ranges_of_the_same_equality_given_twice() -> None:
    # The problem of `test_the_same_equality_given_twice`: the two multipliers add up
    # to -0.2, and neither has a sign to keep, so each may be any number.
    assembly = assemble(
        {"cost": lambda first, second: (first - 0.3) ** 2 + (second - 0.9) ** 2, "total": total}
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (-2.0, 2.0), "second": (-2.0, 2.0)},
        constraints=[equal_to("total", 1.0), equal_to("total", 1.0)],
    )

    assert result.converged
    assert result.multiplier_ranges == ((-np.inf, np.inf), (-np.inf, np.inf))


def test_the_ranges_of_the_same_inequality_given_twice() -> None:
    # Minimize x**2 + y**2 subject to x + y >= 1, given twice. The multiplier of the
    # one constraint, 1, is shared by the two in any way that leaves neither negative:
    # each may be anything from 0 to 1.
    result = optimize(
        PLANE,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[at_least("total", 1.0), at_least("total", 1.0)],
    )

    assert result.converged
    assert_allclose(sum(result.multipliers), 1.0, rtol=1e-6)
    assert_allclose(result.multiplier_ranges, [(0.0, 1.0), (0.0, 1.0)], rtol=0.0, atol=1e-6)


def test_the_ranges_of_one_inequality_given_at_two_lengths() -> None:
    # Minimize x**2 + y**2 subject to x + y >= 1 and to 3 (x + y) + 1 >= 4, which is
    # the same half plane. At the optimum (1/2, 1/2) the gradient of the cost, (1, 1),
    # is m (1, 1) + n (3, 3) wherever m + 3 n = 1. With neither negative, m goes from
    # 0 to 1 and n from 0 to 1/3.
    assembly = assemble(
        {
            "squared_distance": squared_distance,
            "total": total,
            "stretched_total": lambda total: 3.0 * total + 1.0,
        }
    )

    result = optimize(
        assembly,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[at_least("total", 1.0), at_least("stretched_total", 4.0)],
    )

    assert result.converged
    assert_allclose(result.multipliers[0] + 3.0 * result.multipliers[1], 1.0, rtol=1e-6)
    assert_allclose(result.multiplier_ranges, [(0.0, 1.0), (0.0, 1.0 / 3.0)], rtol=0.0, atol=1e-6)


@pytest.mark.parametrize("stretch", [1.0e8, 1.0e12])
def test_the_ranges_of_one_inequality_given_at_very_different_lengths(stretch: float) -> None:
    # Minimize x**2 + y**2 subject to x + y >= 1, given twice, and to
    # stretch (x + y - 1) + 1 >= 1, which is the same half plane. At the optimum
    # (1/2, 1/2) the gradient of the cost, (1, 1), is (m + n + stretch k) (1, 1). With
    # none of the three negative, m and n go from 0 to 1 and k from 0 to 1 / stretch.
    assembly = assemble(
        {
            "squared_distance": squared_distance,
            "total": total,
            "stretched_total": lambda total: stretch * (total - 1.0) + 1.0,
        }
    )

    result = optimize(
        assembly,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[
            at_least("total", 1.0),
            at_least("total", 1.0),
            at_least("stretched_total", 1.0),
        ],
    )

    lengths = np.array([1.0, 1.0, stretch])
    ranges = np.array(result.multiplier_ranges) * lengths[:, None]
    assert result.converged
    assert_allclose(np.array(result.multipliers) @ lengths, 1.0, rtol=1e-6)
    assert_allclose(ranges[:, 0], np.zeros(3), rtol=0.0, atol=1e-6)
    assert_allclose(ranges[:, 1], np.ones(3), rtol=1e-6)


def test_the_ranges_at_a_corner_with_a_constraint_far_looser_than_the_others() -> None:
    # Minimize x**2 / 2 + 3 y**2 / 2 + z**2 / 2 subject to y >= 1, x >= 1, z >= 1 and
    # x + y + 1e-8 z >= 2 + 1e-8. At the optimum (1, 1, 1) all four hold with equality
    # and the gradient of the cost is (1, 3, 1). With m the multiplier of the last,
    # those of the first three are 3 - m, 1 - m and 1 - 1e-8 m, and none may be
    # negative: m goes from 0 to 1, the first from 2 to 3 and the second from 0 to 1.
    # The third stays within 1e-8 of 1. It alone would allow m up to 1e8.
    assembly = assemble(
        {
            "cost": lambda first, second, third: 0.5 * first**2 + 1.5 * second**2 + 0.5 * third**2,
            "weighted_total": lambda first, second, third: first + second + 1.0e-8 * third,
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (-5.0, 5.0), "second": (-5.0, 5.0), "third": (-5.0, 5.0)},
        constraints=[
            at_least("second", 1.0),
            at_least("first", 1.0),
            at_least("third", 1.0),
            at_least("weighted_total", 2.0 + 1.0e-8),
        ],
    )

    assert result.converged
    assert_allclose(
        result.multiplier_ranges,
        [(2.0, 3.0), (0.0, 1.0), (1.0, 1.0), (0.0, 1.0)],
        rtol=0.0,
        atol=1e-6,
    )


def test_the_ranges_where_the_pull_on_a_limit_bounds_one_of_two_like_gradients() -> None:
    # Minimize x**2 + y**2 + 1.001 z with z from 0 to 5, subject to x + y + z >= 1 and
    # x + y + 1.005 z >= 1. At the optimum (1/2, 1/2, 0) the gradient of the cost,
    # (1, 1, 1.001), is m (1, 1, 1) + n (1, 1, 1.005) plus the pull on the lower limit
    # of z: m + n = 1, and the pull, 1.001 - m - 1.005 n = 0.001 - 0.005 n, must not
    # be negative. So n goes from 0 to 0.2 and m from 0.8 to 1. The two gradients
    # differ along z by 0.005 of their size there, which is no rounding.
    assembly = assemble(
        {
            "cost": lambda first, second, third: first**2 + second**2 + 1.001 * third,
            "total": lambda first, second, third: first + second + third,
            "tilted_total": lambda first, second, third: first + second + 1.005 * third,
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (-5.0, 5.0), "second": (-5.0, 5.0), "third": (0.0, 5.0)},
        constraints=[at_least("total", 1.0), at_least("tilted_total", 1.0)],
    )

    assert result.converged
    assert_allclose(result.multiplier_ranges, [(0.8, 1.0), (0.0, 0.2)], rtol=0.0, atol=1e-6)


@pytest.mark.parametrize(
    ("relation", "expected"),
    [(at_least, (0.0, math.nan)), (at_most, (math.nan, 0.0))],
)
def test_an_end_that_could_not_be_found_is_not_a_number(
    monkeypatch: pytest.MonkeyPatch,
    relation: Callable[[str, float], Constraint],
    expected: tuple[float, float],
) -> None:
    # Minimize x**2 + y**2 with x + y at least 1, given twice, or with -(x + y) at
    # most -1, given twice. The two multipliers share 1, or -1 for the upper bound:
    # each goes from 0 to 1, or from -1 to 0. Where the end away from zero is not
    # found, it is not a number, and the end at zero is still given: the lower one for
    # a lower bound and the upper one for an upper bound.
    furthest = active_set._furthest
    calls: list[int] = []

    def failing_rise(*arguments: Any) -> float:
        calls.append(len(calls))
        return math.nan if calls[-1] % 2 == 1 else furthest(*arguments)

    monkeypatch.setattr(active_set, "_furthest", failing_rise)
    sign = 1.0 if relation is at_least else -1.0
    assembly = assemble(
        {
            "squared_distance": squared_distance,
            "signed_total": lambda first, second: sign * (first + second),
        }
    )

    result = optimize(
        assembly,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[relation("signed_total", sign), relation("signed_total", sign)],
    )

    assert result.converged
    assert len(calls) == 4
    assert_allclose(sum(result.multipliers), sign, rtol=1e-6)
    assert_allclose(
        result.multiplier_ranges, [expected, expected], rtol=0.0, atol=1e-6, equal_nan=True
    )


def test_the_range_of_a_multiplier_beside_two_that_share_a_gradient() -> None:
    # Minimize x**2 + y**2 subject to x + y >= 1, given twice, and x >= 0.6. The
    # optimum is (0.6, 0.4), where the gradient of the cost, (1.2, 0.8), is 0.8 times
    # (1, 1) plus 0.4 times (1, 0). The two copies share the 0.8 in any way that
    # leaves neither negative. The third gradient depends on neither of them, so its
    # multiplier is the only one: 0.4.
    result = optimize(
        PLANE,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[at_least("total", 1.0), at_least("first", 0.6), at_least("total", 1.0)],
    )

    assert result.converged
    assert_allclose(result.values["first"], 0.6, rtol=1e-6)
    assert_allclose(result.values["second"], 0.4, rtol=1e-6)
    assert_allclose(result.multipliers[1], 0.4, rtol=1e-6)
    assert result.multiplier_ranges[1] == (result.multipliers[1], result.multipliers[1])
    assert_allclose(result.multiplier_ranges[0], (0.0, 0.8), rtol=0.0, atol=1e-6)
    assert_allclose(result.multiplier_ranges[2], (0.0, 0.8), rtol=0.0, atol=1e-6)


def test_the_range_of_a_multiplier_is_in_the_units_of_the_multiplier() -> None:
    # The corner problem with a cost a thousand times larger and a constrained
    # quantity four times larger: minimize 1000 (-x + y / 2) subject to 4 (y - x) >= 0.
    # At the corner (1, 1) the gradient of the cost, (-1000, 500), is m (-4, 4) plus
    # what the two upper limits hold, (4 m - 1000, 500 - 4 m), neither of which may be
    # positive: m goes from 125 to 250, in units of the cost per unit of the bound.
    assembly = assemble(
        {
            "cost": lambda first, second: 1000.0 * (-first + 0.5 * second),
            "gap": lambda first, second: 4.0 * (second - first),
        }
    )

    result = optimize(
        assembly,
        "cost",
        {"first": (0.0, 1.0), "second": (0.0, 1.0)},
        constraints=[at_least("gap", 0.0)],
    )

    assert result.converged
    assert_allclose(result.multiplier_ranges, [(125.0, 250.0)], rtol=1e-9)
    assert 125.0 * (1.0 - 1e-9) <= result.multipliers[0] <= 250.0 * (1.0 + 1e-9)


@pytest.mark.parametrize("iteration_limit", [0, 500])
def test_a_result_that_did_not_converge_has_no_ranges(iteration_limit: int) -> None:
    # x + y >= 1 and x + y <= 0 cannot both hold, and their gradients are opposite:
    # at a minimum, the multiplier of either could rise without end. No point is
    # verified, with no iteration or with many, so every end is zero.
    result = optimize(
        PLANE,
        "squared_distance",
        PLANE_VARIABLES,
        constraints=[at_least("total", 1.0), at_most("total", 0.0)],
        iteration_limit=iteration_limit,
    )

    assert not result.converged
    assert result.multipliers == (0.0, 0.0)
    assert result.multiplier_ranges == ((0.0, 0.0), (0.0, 0.0))


@pytest.mark.parametrize(
    ("variable_count", "constraint_count", "expected_batch_sizes"),
    [(32, 2, []), (33, 0, [8]), (33, 1, [8, 8]), (33, 2, [8, 8, 8])],
)
def test_second_derivatives_are_taken_in_batches_only_beyond_32_variables(
    monkeypatch: pytest.MonkeyPatch,
    variable_count: int,
    constraint_count: int,
    expected_batch_sizes: list[int],
) -> None:
    # Beyond 32 variables the second derivatives are taken forward over reverse, 8
    # directions at a time: those of the minimized quantity, then those of each
    # constraint by themselves. Without a constraint only those of the minimized
    # quantity are. The second constraint, sum(x**2) >= n / 64, has room at the optimum
    # of the first, where sum(x**2) is n / 16.
    asked: list[int] = []
    mapped: list[int | None] = []
    forward_over_reverse = optimization._second_derivatives
    original_map = jax.lax.map

    def recording_second_derivatives(
        function: Callable[[jax.Array], jax.Array], batch_size: int
    ) -> Callable[[jax.Array], jax.Array]:
        asked.append(batch_size)
        return forward_over_reverse(function, batch_size)

    def recording_map(function: Any, values: Any, *, batch_size: int | None = None) -> Any:
        mapped.append(batch_size)
        return original_map(function, values, batch_size=batch_size)

    monkeypatch.setattr(optimization, "_second_derivatives", recording_second_derivatives)
    monkeypatch.setattr(jax.lax, "map", recording_map)
    ball, variables = ball_problem(variable_count)
    constraints = [
        at_most("squared_norm", variable_count / 16.0),
        at_least("squared_norm", variable_count / 64.0),
    ][:constraint_count]

    result = optimize(ball, "cost", variables, constraints=constraints)

    assert result.converged
    assert asked == expected_batch_sizes
    assert set(mapped) == set(expected_batch_sizes)


def weighted_square_and_cubic(
    variable_count: int,
) -> tuple[
    NDArray[np.float64],
    list[Callable[[jax.Array], jax.Array]],
    list[NDArray[np.float64]],
]:
    """A point, two functions of it and their second derivatives there, in closed form.

    With S the sum of the x and w the weights 1 to n, the second derivatives of
    (w . x)**2 are 2 w_i w_j, and those of S sum(x**3) are 3 x_i**2 + 3 x_j**2, plus
    6 S x_i where i is j. Neither matrix has a zero entry.
    """
    point = np.linspace(0.1, 0.9, variable_count)
    weights = np.arange(1.0, variable_count + 1.0)
    squares = 3.0 * point**2
    functions: list[Callable[[jax.Array], jax.Array]] = [
        lambda row: (jnp.asarray(weights) @ row) ** 2,
        lambda row: jnp.sum(row) * jnp.sum(row**3),
    ]
    expected = [
        2.0 * np.outer(weights, weights),
        squares[:, None] + squares[None, :] + np.diag(6.0 * np.sum(point) * point),
    ]
    return point, functions, expected


@pytest.mark.parametrize("batch_size", [1, 8, 32, 33, 64])
def test_the_second_derivatives_do_not_depend_on_the_size_of_a_batch(batch_size: int) -> None:
    # 33 variables are several batches of 1 and of 8, a batch of 32 and one of 1, one
    # whole batch of 33, and less than a batch of 64.
    point, functions, expected = weighted_square_and_cubic(33)

    for function, matrix in zip(functions, expected, strict=True):
        second_derivatives = _second_derivatives(function, batch_size)(jnp.asarray(point))

        assert second_derivatives.shape == (33, 33)
        assert_allclose(second_derivatives, matrix, rtol=1e-13)


def test_the_second_derivatives_of_several_functions_are_one_matrix_for_each() -> None:
    # The two matrices differ, so that one in the place of the other would show, and 33
    # variables is more than four batches of 8.
    variable_count = 33
    point, functions, expected = weighted_square_and_cubic(variable_count)

    second_derivatives = _second_derivatives_of_each(functions)(jnp.asarray(point))

    assert second_derivatives.shape == (2, variable_count, variable_count)
    assert_allclose(second_derivatives[0], expected[0], rtol=1e-13)
    assert_allclose(second_derivatives[1], expected[1], rtol=1e-13)


def recorded_problems(monkeypatch: pytest.MonkeyPatch) -> list[ScaledProblem]:
    """Record every scaled problem that `optimize` hands to SLSQP from here on."""
    problems: list[ScaledProblem] = []

    def recording_run(
        problem: ScaledProblem, point: Any, objective_scale: float, iteration_limit: int
    ) -> Any:
        problems.append(problem)
        return _run(problem, point, objective_scale, iteration_limit)

    monkeypatch.setattr(optimization, "_run", recording_run)
    return problems


@pytest.mark.parametrize("variable_count", [32, 33, 40, 41])
def test_the_minimized_quantity_gets_its_second_derivatives_in_the_scaled_variables(
    monkeypatch: pytest.MonkeyPatch, variable_count: int
) -> None:
    # The variables run from -1 to 1, so that x = 2 s - 1 with s the scaled variable,
    # and a second derivative with respect to s is 4 times that with respect to x. The
    # cost is S sum(x**3), whose second derivatives `weighted_square_and_cubic` gives
    # in closed form: they change with the point, so that a matrix taken at another
    # point would show, and they are in the units of the cost, over no scale. 32
    # variables take them all at once. Beyond that they are taken 8 directions at a
    # time: 33 are four batches and one direction more, 40 are five batches and nothing
    # more, and 41 are five batches and one direction more.
    row, functions, expected = weighted_square_and_cubic(variable_count)
    assembly = assemble({"cost": functions[1]})
    variables = {"row": (np.full(variable_count, -1.0), np.full(variable_count, 1.0))}
    problems = recorded_problems(monkeypatch)

    optimize(assembly, "cost", variables, start={"row": row}, iteration_limit=1)
    second_derivatives = problems[0].objective_hessian(jnp.asarray((row + 1.0) / 2.0))

    assert second_derivatives.shape == (variable_count, variable_count)
    assert_allclose(second_derivatives, 4.0 * expected[1], rtol=1e-12)


@pytest.mark.parametrize("variable_count", [32, 33])
def test_each_constraint_gets_its_own_second_derivatives_over_its_own_scale(
    monkeypatch: pytest.MonkeyPatch, variable_count: int
) -> None:
    # The variables run from -1 to 1, so that x = 2 s - 1 with s the scaled variable,
    # and a second derivative with respect to s is 4 times that with respect to x. The
    # margin of sum(x**2) <= q is q - sum(x**2), whose second derivatives are -2 on the
    # diagonal: -8 in s. The margin of (w . x)**2 >= p is (w . x)**2 - p, whose second
    # derivatives are 2 w_i w_j: 8 w_i w_j in s. `optimize` divides each margin by a
    # scale of its own, which is read here as the margin in closed form over the margin
    # it gives. The two constraints differ in their relation, in their scale and in
    # their matrix, so that a matrix under the wrong constraint, a wrong sign or the
    # scale of the other would show. 32 variables take them forward, 33 in reverse.
    weights = np.arange(1.0, variable_count + 1.0) / variable_count
    assembly = assemble(
        {
            "cost": lambda row: jnp.sum((row - 0.5) ** 2),
            "squared_norm": lambda row: jnp.sum(row**2),
            "weighted_square": lambda row: (jnp.asarray(weights) @ row) ** 2,
        }
    )
    variables = {"row": (np.full(variable_count, -1.0), np.full(variable_count, 1.0))}
    squared_norm_bound, weighted_square_bound = 0.75 * variable_count, 0.125
    problems = recorded_problems(monkeypatch)

    optimize(
        assembly,
        "cost",
        variables,
        constraints=[
            at_most("squared_norm", squared_norm_bound),
            at_least("weighted_square", weighted_square_bound),
        ],
        iteration_limit=1,
    )
    scaled = np.linspace(0.1, 0.9, variable_count)
    row = 2.0 * scaled - 1.0
    margins = np.array(
        [squared_norm_bound - np.sum(row**2), (weights @ row) ** 2 - weighted_square_bound]
    )

    scales = margins / np.asarray(problems[0].margins(jnp.asarray(scaled)))
    second_derivatives = np.asarray(problems[0].margins_hessian(jnp.asarray(scaled)))

    assert second_derivatives.shape == (2, variable_count, variable_count)
    assert_allclose(
        second_derivatives[0], -8.0 * np.eye(variable_count) / scales[0], rtol=1e-12, atol=1e-13
    )
    assert_allclose(second_derivatives[1], 8.0 * np.outer(weights, weights) / scales[1], rtol=1e-12)


@pytest.mark.parametrize(("variable_count", "expected_mode"), [(32, "forward"), (33, "reverse")])
def test_first_derivatives_are_taken_forward_up_to_32_variables_and_in_reverse_beyond(
    monkeypatch: pytest.MonkeyPatch, variable_count: int, expected_mode: str
) -> None:
    # The derivatives of sum(x**2) and of sum(x) are 2 x and 1 in either mode.
    modes: list[str] = []
    forward, reverse = jax.jacfwd, jax.jacrev

    def recording_forward(function: Any) -> Any:
        modes.append("forward")
        return forward(function)

    def recording_reverse(function: Any) -> Any:
        modes.append("reverse")
        return reverse(function)

    monkeypatch.setattr(jax, "jacfwd", recording_forward)
    monkeypatch.setattr(jax, "jacrev", recording_reverse)
    point = jnp.linspace(0.1, 0.9, variable_count)

    derivatives = _first_derivatives(
        lambda row: jnp.stack([jnp.sum(row**2), jnp.sum(row)]), variable_count
    )(point)

    assert modes == [expected_mode]
    assert_allclose(derivatives, [2.0 * np.asarray(point), np.ones(variable_count)], rtol=1e-14)


def test_the_optimizer_evaluates_the_constraints_once_at_each_point() -> None:
    # Minimize x**2 + y**2 subject to x + y >= 1 and x >= 0.2, in variables that run
    # from 0 to 1: the optimum is (1/2, 1/2). SLSQP asks for the two constraints one
    # after the other at each point, and both read the same evaluation, so the
    # constraints are never evaluated twice running at one point.
    points: list[NDArray[np.float64]] = []

    def cost(point: jax.Array) -> jax.Array:
        return jnp.sum(point**2)

    def margins(point: jax.Array) -> jax.Array:
        return jnp.stack([point[0] + point[1] - 1.0, point[0] - 0.2])

    def counted_margins(point: jax.Array) -> jax.Array:
        points.append(np.array(point))
        return margins(point)

    problem = ScaledProblem(
        objective_and_gradient=jax.value_and_grad(cost),
        objective_hessian=jax.hessian(cost),
        margins=counted_margins,
        margins_jacobian=jax.jacfwd(margins),
        margins_hessian=jax.jacfwd(jax.jacfwd(margins)),
        is_equality=np.array([False, False]),
        offsets=np.zeros(2),
    )

    solution = _run(problem, np.array([0.9, 0.8]), 1.0, 50)

    assert solution.success
    assert_allclose(solution.x, [0.5, 0.5], rtol=1e-6)
    assert len(points) > 2
    assert all(not np.array_equal(earlier, later) for earlier, later in itertools.pairwise(points))


def test_an_array_starts_in_the_middle_of_its_limits_or_where_its_start_says() -> None:
    # With no iteration allowed the result is the start. Without a start every entry
    # is in the middle of its own limits, and a start of one row is repeated for each.
    lower = np.array([[-1.0, 0.0, 0.5], [-2.0, 0.5, 0.25]])
    upper = np.array([[1.0, 4.0, 0.5], [0.0, 0.5, 0.75]])

    middle = optimize(GRID, "cost", {"grid": (lower, upper)}, iteration_limit=0)
    started = optimize(
        GRID,
        "cost",
        {"grid": (lower, upper)},
        start={"grid": np.array([-0.5, 0.5, 0.5])},
        iteration_limit=0,
    )

    assert np.asarray(middle.values["grid"]).tolist() == [[0.0, 2.0, 0.5], [-1.0, 0.5, 0.5]]
    assert np.asarray(started.values["grid"]).tolist() == [[-0.5, 0.5, 0.5], [-0.5, 0.5, 0.5]]


def exactly(values: Any) -> list[Fraction]:
    """Return the rational numbers that floating-point numbers are."""
    return [Fraction(float(value)) for value in np.ravel(values)]


def products(first: list[Fraction], second: list[Fraction]) -> Fraction:
    """Return the sum of the products of two lists of rational numbers."""
    return sum((one * other for one, other in zip(first, second, strict=True)), Fraction(0))


def exact_quadratic(
    curvature: NDArray[np.float64], linear: NDArray[np.float64], point: Any
) -> Fraction:
    """Return ``point @ curvature @ point / 2 + linear @ point`` without rounding."""
    place = exactly(point)
    rows = [products(exactly(row), place) for row in curvature]
    return products(rows, place) / 2 + products(exactly(linear), place)


def quadratic_problem(
    curvature: NDArray[np.float64],
    slope: NDArray[np.float64],
    rates: NDArray[np.float64],
    bend: NDArray[np.float64],
) -> Assembly:
    """Assemble a quadratic cost and one quadratic margin of the array ``position``."""
    second, linear = jnp.asarray(curvature), jnp.asarray(slope)
    first, bent = jnp.asarray(rates), jnp.asarray(bend)
    return assemble(
        {
            "cost": lambda position: 0.5 * position @ second @ position + linear @ position,
            "margin": lambda position: first @ position + 0.5 * position @ bent @ position,
        }
    )


def what_counts(curvature: NDArray[np.float64], slope: NDArray[np.float64], point: Any) -> float:
    """Return 64 rounding errors of the sum of the magnitudes of the terms of a quadratic."""
    size = np.abs(np.asarray(point))
    terms = np.abs(slope) @ size + 0.5 * size @ np.abs(curvature) @ size
    return float(64.0 * np.finfo(np.float64).eps * terms)


def test_converged_does_not_say_how_near_a_lower_point_is_past_a_linear_constraint() -> None:
    # The maintainer's example of 2026-12-22. With N = 100, a = 10, G = a**2 + N, the sum
    # s = a x0 + x1 + ... + xN with the gradient g, and p = x - s g / G, minimize
    # m s + x0 s / G - a s**2 / (2 G**2) + 1e-4 p.p / 2 over s >= 0, between -1/2 and 1/2, from
    # x = 0. There the gradient is m g, so that the constraint holds the point with the
    # multiplier m = 1.02 * 2e-7 / G, and where s = 0 the cost is 1e-4 x.x / 2: the start is a
    # strict local minimum. The point with x0 = -d and every other variable +d has
    # s = (N - a) d = 90 d and p = (-5.5 d, 0.55 d, ...), so that the cost there is
    # 90 m d - (0.45 + 1.0125 - 1e-4 * 60.5 / 2) d**2 = 9.18e-8 d - 1.459475 d**2. It is
    # higher than at the start by 9.4131e-16 for d = 5e-8, and lower from d = 6.29e-8 on, by
    # 7.2543e-16 for d = 7e-8. The cost has no terms at the start, and so no rounding error.
    count, weight = 100, 10.0
    total = weight**2 + count
    gradient = np.concatenate([[weight], np.ones(count)])
    multiplier = 1.02 * 2.0e-7 / total

    def held(position: jax.Array) -> jax.Array:
        return jnp.asarray(gradient) @ position

    def cost(position: jax.Array) -> jax.Array:
        along = held(position)
        off = position - along * jnp.asarray(gradient) / total
        coupled = position[0] * along / total - weight * along**2 / (2.0 * total**2)
        return multiplier * along + coupled + 1.0e-4 * (off @ off) / 2.0

    def exact_cost(point: NDArray[np.float64]) -> tuple[Fraction, Fraction]:
        place, rates, whole = exactly(point), exactly(gradient), Fraction(total)
        along = products(rates, place)
        off = [value - along * rate / whole for value, rate in zip(place, rates, strict=True)]
        coupled = place[0] * along / whole - Fraction(weight) * along**2 / (2 * whole**2)
        level = Fraction(1.0e-4) * sum(value * value for value in off) / 2
        return Fraction(multiplier) * along + coupled + level, along

    limits = (np.full(count + 1, -0.5), np.full(count + 1, 0.5))
    result = optimize(
        assemble({"cost": cost, "held": held}),
        "cost",
        {"position": limits},
        constraints=[at_least("held", 0.0)],
        start={"position": np.zeros(count + 1)},
    )

    point = np.asarray(result.values["position"])
    at_result, _ = exact_cost(point)
    away = np.concatenate([[-1.0], np.ones(count)])
    higher, _ = exact_cost(point + 5.0e-8 * away)
    lower, held_there = exact_cost(point + 7.0e-8 * away)
    assert result.converged
    assert_allclose(point, 0.0, rtol=0.0, atol=1e-12)
    assert held_there > 0
    assert_allclose(float(higher - at_result), 9.4131e-16, rtol=1e-4)
    assert_allclose(float(lower - at_result), -7.2543e-16, rtol=1e-4)


def test_converged_does_not_say_how_near_a_lower_point_is_past_an_oblique_constraint() -> None:
    # Ten variables and one inequality n.(y - x) >= 0 with |n| = 1, whose last component is
    # -1/2 and whose others are equal. The cost is m n.(y - x) + (y - x) L (y - x) / 2, with
    # L n = g = (-1e-3, ..., -1e-3, -1), the curvature c = n.g along n and 0.1 along the
    # constraint. At x the gradient is m n: the constraint holds x with the multiplier m, and
    # the cost curves upward along it. A move of 1e-7 changes the multiplier by at most
    # 1e-7 times the sum of the magnitudes of the components of g, and m is 1.02 times
    # twice that, which is clearly positive. The step d = -r sign(g) changes n.d L d by
    # -r**2 sum |g|, so that the cost changes by m r n.d' + r**2 d' L d' / 2 with d' = d / r,
    # which is negative for r = 1.5e-7: a point that meets the constraint, 1.5e-7 away in
    # every variable, is lower by many times the 64 rounding errors of the terms of the cost.
    size, corner, last, tangent, ratio, place = 10, 1.0e-3, 0.5, 0.1, 1.02, 0.01
    normal = np.full(size, np.sqrt((1.0 - last**2) / (size - 1)))
    normal[-1] = -last
    turning = np.full(size, -corner)
    turning[-1] = -1.0
    along = float(normal @ turning)
    rest = turning - along * normal
    curvature = along * np.outer(normal, normal) + np.outer(normal, rest) + np.outer(rest, normal)
    curvature = curvature + tangent * (np.eye(size) - np.outer(normal, normal))
    curvature = 0.5 * (curvature + curvature.T)
    minimum = np.full(size, place)
    multiplier = ratio * 2.0e-7 * float(np.sum(np.abs(normal @ curvature)))
    slope = multiplier * normal - curvature @ minimum
    problem = quadratic_problem(curvature, slope, normal, np.zeros((size, size)))

    result = optimize(
        problem,
        "cost",
        {"position": (np.zeros(size), np.ones(size))},
        constraints=[at_least("margin", float(normal @ minimum))],
        start={"position": minimum},
    )

    point = np.asarray(result.values["position"])
    away = -np.sign(normal @ curvature)
    other = point + 1.5e-7 * away
    expected = multiplier * 1.5e-7 * (normal @ away) + 0.5 * 1.5e-7**2 * (away @ curvature @ away)
    change = exact_quadratic(curvature, slope, other) - exact_quadratic(curvature, slope, point)
    exact_margin = products(exactly(normal), exactly(other)) - Fraction(float(normal @ minimum))
    assert result.converged
    assert_allclose(point, minimum, rtol=0.0, atol=1e-9)
    assert exact_margin > 0
    assert_allclose(float(change), expected, rtol=1e-3)
    assert float(change) < -50.0 * what_counts(curvature, slope, point)


def test_converged_does_not_say_how_near_a_lower_point_is_along_a_curved_constraint() -> None:
    # With s and w the two variables less 0.05, minimize m w + (e - m k) s**2 / 2 + b s w
    # over w >= k s**2 / 2, for k = 1e6, m = 1e-6, e = 0.1 and b = 1. The constraint holds
    # s = w = 0 with the multiplier m, which a move of 1e-7 changes by 1e-7 b, a fifth of m
    # for the two together: it is clearly positive. On the constraint the cost is
    # e s**2 / 2 + b k s**3 / 2, a strict minimum at s = 0 that is lower again from
    # s = -e / (b k) = -1e-7 on: at s = -1.5e-7 by 1.6875e-15 - 1.125e-15 = 5.625e-16, which is
    # several times the 64 rounding errors of the terms of the cost. Above the constraint
    # the cost rises with w at that s, by m + b s > 0.
    bend, multiplier, level, coupling, place = 1.0e6, 1.0e-6, 0.1, 1.0, 0.05
    curvature = np.array([[level - multiplier * bend, coupling], [coupling, 0.0]])
    minimum = np.array([place, place])
    slope = np.array([0.0, multiplier]) - curvature @ minimum
    rates = np.array([bend * place, 1.0])
    bent = np.array([[-bend, 0.0], [0.0, 0.0]])
    bound = place + 0.5 * bend * place**2
    problem = quadratic_problem(curvature, slope, rates, bent)

    def exact_margin(point: NDArray[np.float64]) -> Fraction:
        linear = products(exactly(rates), exactly(point))
        return linear + exact_quadratic(bent, np.zeros(2), point) - Fraction(bound)

    result = optimize(
        problem,
        "cost",
        {"position": (np.zeros(2), np.ones(2))},
        constraints=[at_least("margin", bound)],
        start={"position": minimum},
    )

    point = np.asarray(result.values["position"])
    other = np.array([place - 1.5e-7, place + 0.5 * bend * 1.5e-7**2])
    while exact_margin(other) < 0:
        other[1] = np.nextafter(other[1], 1.0)
    change = exact_quadratic(curvature, slope, other) - exact_quadratic(curvature, slope, point)
    assert result.converged
    assert_allclose(point, minimum, rtol=0.0, atol=1e-9)
    assert np.max(np.abs(other - point)) < 2.0e-7
    assert_allclose(float(change), -5.625e-16, rtol=0.05)
    assert float(change) < -5.0 * what_counts(curvature, slope, point)


@pytest.mark.parametrize("start", [0.0, -0.25])
def test_a_saddle_that_a_very_small_coupling_hides_is_left(start: float) -> None:
    # The first example of issue 101: -b**2 / 2 + 1e-9 a b + q + a q over q >= 0, where the
    # test of the second-order conditions does not see the curvature -1 along b behind the
    # coupling of 1e-9 to a. From the middle, where q >= 0 holds q with the multiplier 1,
    # `optimize` reported the saddle as converged with the cost 0. From b = -1/4 it ended at
    # b = -1/2 with a = 2.5e-10, off its limits, and with the multiplier 1 where 1 + a is 1.5
    # at the least. The refinement now looks for a lower point where the proof of a minimum
    # does not hold, and ends at the least from both: -1/8 - 1e-9 / 4, with b on a limit and
    # a on the opposite one. From the middle either end is as good.
    saddle = assemble(
        {
            "cost": lambda a, b, q: -(b**2) / 2 + 1.0e-9 * a * b + q + a * q,
            "held": lambda q: q,
        }
    )
    limits = {name: (-0.5, 0.5) for name in ("a", "b", "q")}

    result = optimize(
        saddle,
        "cost",
        limits,
        constraints=[at_least("held", 0.0)],
        start={"a": 0.0, "b": start, "q": 0.0},
    )

    a, b, q = (float(result.values[name]) for name in ("a", "b", "q"))
    assert result.converged
    assert result.message == active_set.MESSAGE_VERIFIED
    assert (abs(a), abs(b), q) == (0.5, 0.5, 0.0)
    assert a == -b
    assert start == 0.0 or b == -0.5
    assert_allclose(result.values["cost"], -0.125 - 2.5e-10, rtol=1e-12)
    assert_allclose(result.multipliers, [1.0 + a], rtol=1e-9)


def test_a_slope_that_a_move_within_the_tolerance_could_cancel_is_followed() -> None:
    # The third example of issue 101: 9e-8 z + q + z q over q >= 0. A move of q by 1e-7, which
    # the constraint does not allow, would cancel the slope along z through the coupling, and
    # `optimize` reported the middle as converged. The cost is least at z = -1/2, where it is
    # -4.5e-8 and the multiplier of the constraint, 1 + z, is 1/2.
    level = assemble({"cost": lambda z, q: 9.0e-8 * z + q + z * q, "held": lambda q: q})

    result = optimize(
        level,
        "cost",
        {"z": (-0.5, 0.5), "q": (-0.5, 0.5)},
        constraints=[at_least("held", 0.0)],
        start={"z": 0.0, "q": 0.0},
    )

    assert result.converged
    assert (float(result.values["z"]), float(result.values["q"])) == (-0.5, 0.0)
    assert_allclose(result.values["cost"], -4.5e-8, rtol=1e-12)
    assert_allclose(result.multipliers, [0.5], rtol=1e-9)


@pytest.mark.parametrize("is_limit", [True, False])
def test_a_slope_past_a_bound_that_holds_with_the_wrong_sign_is_followed(is_limit: bool) -> None:
    # z - 9e-8 q + z q over z >= 0, from zero, with q held at zero by its lower limit or by
    # the inequality q >= 0. The cost falls along q by 9e-8, which a move of z by 1e-7 would
    # cancel: the bound on q counted as holding it, with a pull of the wrong sign within the
    # tolerance, and `optimize` reported the start as converged with the multiplier 1 of
    # z >= 0. At q = 1/2 the cost is 4.5e-8 lower and that multiplier, 1 + q, is 1.5.
    functions: dict[str, Callable[..., Any]] = {
        "cost": lambda z, q: z - 9.0e-8 * q + z * q,
        "held": lambda z: z,
    }
    constraints = [at_least("held", 0.0)]
    if not is_limit:
        functions["other"] = lambda q: q
        constraints.append(at_least("other", 0.0))

    result = optimize(
        assemble(functions),
        "cost",
        {"z": (-0.5, 0.5), "q": (0.0 if is_limit else -0.5, 0.5)},
        constraints=constraints,
        start={"z": 0.0, "q": 0.0},
    )

    assert result.converged
    assert (float(result.values["z"]), float(result.values["q"])) == (0.0, 0.5)
    assert_allclose(result.values["cost"], -4.5e-8, rtol=1e-12)
    assert_allclose(result.multipliers[0], 1.5, rtol=1e-9)
    assert is_limit or result.multipliers[1] == 0.0


def test_the_saddle_under_a_bound_with_a_small_multiplier_is_left_for_a_minimum() -> None:
    # The second example of issue 101, and the example of issue 129: on the bound
    # v >= K u**2 / 2, with w = -v - H u, the cost is (M K - C - H**2) u**2 / 2, which is
    # -2.5e-4 u**2, and `optimize` reported u = v = w = 0 as converged. It leaves that point
    # along the bound and ends where v meets its limit, 1/2, with u**2 = 1 / K: the cost is
    # M / 2 - (C + H**2) / (2 K) there, -1.105e-8, and the multiplier of the bound
    # (C + H**2) / K. For u above zero the limit of w stops it 6.6e-7 short, and v ends short
    # of its own, at a minimum that is 1.4e-14 higher: the tolerances take both.
    small, lacking, coupling = 4.2e-7, 1.0e-2, 1.0e-4
    bend = 0.95 * lacking / small
    saddle = assemble(
        {
            "cost": lambda u, v, w: (
                small * v + (v + w) ** 2 / 2 - lacking * u**2 / 2 + coupling * u * (v + w)
            ),
            "margin": lambda u, v: v - bend * u**2 / 2,
        }
    )

    result = optimize(
        saddle,
        "cost",
        {name: (-0.5, 0.5) for name in ("u", "v", "w")},
        constraints=[at_least("margin", 0.0)],
        start={"u": 0.0, "v": 0.0, "w": 0.0},
    )

    least = small / 2 - (lacking + coupling**2) / (2 * bend)
    assert_allclose(least, -1.10528526e-8, rtol=1e-8)
    assert result.converged
    assert_allclose(float(result.values["cost"]), least, rtol=1e-5)
    assert_allclose(abs(float(result.values["u"])), bend**-0.5, rtol=1e-4)
    assert_allclose(float(result.values["v"]), 0.5, rtol=0.0, atol=1e-6)
    assert_allclose(result.multipliers, [(lacking + coupling**2) / bend], rtol=1e-6)
    assert float(result.values["margin"]) >= -1.0e-7


def test_a_point_that_two_bounds_hold_clearly_only_beside_each_other_is_left() -> None:
    # The fourth example of issue 101: e w + v**2 / 2 + h u w over v >= h u w / e and
    # v + w >= 1e7 u**2, with e = 5e-8 and h = 1/2, from zero. `optimize` reported a point
    # within 1e-7 of the start as converged, at a cost of -1.6e-15. At u = -3e-7, v = 0 and
    # w = 1/10 both constraints are met and the cost is -1.0e-8: the result is below that.
    small, coupling = 5.0e-8, 0.5
    functions = {
        "cost": lambda u, v, w: small * w + v**2 / 2 + coupling * u * w,
        "first": lambda u, v, w: v - coupling * u * w / small,
        "second": lambda u, v, w: v + w - 1.0e7 * u**2,
    }
    known = (-3.0e-7, 0.0, 0.1)

    result = optimize(
        assemble(functions),
        "cost",
        {name: (-0.5, 0.5) for name in ("u", "v", "w")},
        constraints=[at_least("first", 0.0), at_least("second", 0.0)],
        start={"u": 0.0, "v": 0.0, "w": 0.0},
    )

    assert_allclose(functions["cost"](*known), -1.0e-8, rtol=1e-12)
    assert min(functions[name](*known) for name in ("first", "second")) >= 0.0
    assert float(result.values["cost"]) < -1.0e-8
    assert min(float(result.values[name]) for name in ("first", "second")) >= -1.0e-7
