r"""Run the recovery of circular coils of section 16.2 of ``docs/validation.md`` by itself.

The tests assert that recovery at its tolerances. This script runs the same case, which
it takes from ``tests/test_coils.py``, and prints what that section reports and no test
asserts: the time of a run, the results from starts beside the one that the section
fixes, the results with the variance of the speed bounded, the curvatures of the squared
flux at the loops, how a search ends, and the result with the first harmonics of the
speed held at zero. Run it from the root of the repository::

    uv run python -W ignore validation/coil_recovery.py recover 1
    uv run python -W ignore validation/coil_recovery.py recover 2
    uv run python -W ignore validation/coil_recovery.py recover 2 1e-6
    uv run python -W ignore validation/coil_recovery.py starts 2
    uv run python -W ignore validation/coil_recovery.py curvatures
    uv run python -W ignore validation/coil_recovery.py end 2 1e-6
    uv run python -W ignore validation/coil_recovery.py pinned

``recover`` takes the order of the coil and, if a third argument is given, bounds
``speed_variance`` by it. ``starts`` takes the order and runs six other starts in turn:
three whose rows differ from those of the section by up to 8 roundings, and three by up
to 1%. At the order 1 the rows that differ are the constant and the sine row, and at the
order 2 the two rows of the second harmonic. ``curvatures`` prints, for each order, the
eigenvalues of the second derivatives of the squared flux at the loops over the largest
of them, with each variable counted over the distance between its limits.

``end`` takes the order and, optionally, the limit of the variance of the speed, runs
that recovery and prints where it ends as the refinement of ``optimize`` sees it, with
private functions of ``bforge._active_set``: what each stage of ``optimize`` did, what
holds the point, the second derivatives of the squared flux, the moves that their model
has and what the squared flux does along each, and how the two lowest directions lie to
those along which the parameter of the coil runs unevenly. ``pinned`` runs the recovery
at the order 2 with two equalities in the place of a limit of the variance: the mean of
the speed times the cosine, and times the sine, of the curve parameter, each over the
mean speed, is zero.

It is no validation and no test: like the batteries of the optimizer it imports
``bforge``, and what it prints depends on the machine where a search ends along a
direction that is level.
"""

import importlib.util
import sys
import time
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

import bforge
from bforge import _active_set, optimization
from bforge.curve import _curve_derivative, _norm

REPOSITORY = Path(__file__).resolve().parent.parent
# The distance between the limits of a coefficient, in m, and of the current, in A.
COEFFICIENT_SPAN = 0.625
CURRENT_SPAN = 62.5e3


def write(line: str) -> None:
    """Write one line to the standard output.

    Parameters
    ----------
    line : str
        The line, without its end.
    """
    sys.stdout.write(line + "\n")


def load_case() -> ModuleType:
    """Import ``tests/test_coils.py``, which holds the case of section 16.2.

    Returns
    -------
    ModuleType
        The module of the tests, with the loops, the limits, the start, the constraints
        and the function that runs the recovery.
    """
    specification = importlib.util.spec_from_file_location(
        "test_coils", REPOSITORY / "tests" / "test_coils.py"
    )
    if specification is None or specification.loader is None:
        raise RuntimeError("tests/test_coils.py cannot be imported")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def start_rows(case: ModuleType, curve_order: int) -> NDArray[np.float64]:
    """Give the rows at which the recovery of a given order starts.

    Parameters
    ----------
    case : ModuleType
        The module of the tests.
    curve_order : int
        The order of the coil, 1 or 2.

    Returns
    -------
    NDArray[np.float64]
        The constant, the sine and the cosine row of the start, and at the order 2 the
        two rows of its second harmonic, in m, of shape ``(2 curve_order + 1, 3)``.
    """
    rows = np.concatenate([case.START_ROWS, case.START_SECOND_HARMONIC])
    return np.asarray(rows[: 2 * curve_order + 1], dtype=np.float64)


def report(
    case: ModuleType,
    label: str,
    curve_order: int,
    rows: NDArray[np.float64],
    speed_variance_limit: float | None,
) -> None:
    """Run one recovery and print what it gives.

    Parameters
    ----------
    case : ModuleType
        The module of the tests.
    label : str
        What to call the run in the line that is printed.
    curve_order : int
        The order of the coil, 1 or 2.
    rows : NDArray[np.float64]
        The rows of coefficients at which the coil starts, in m.
    speed_variance_limit : float | None
        The largest ``speed_variance`` allowed, or no such constraint.
    """
    seconds = []
    optimize = case.optimize

    def timed_optimize(*arguments: object, **options: object) -> bforge.OptimizationResult:
        """Call ``optimize`` and keep how long the call took.

        Parameters
        ----------
        *arguments : object
            The positional arguments of ``optimize``.
        **options : object
            Its keyword arguments.

        Returns
        -------
        bforge.OptimizationResult
            What ``optimize`` returns.
        """
        began = time.perf_counter()
        result: bforge.OptimizationResult = optimize(*arguments, **options)
        seconds.append(time.perf_counter() - began)
        return result

    case.optimize = timed_optimize
    try:
        result, flux_at_start = case.recover_the_loop(
            curve_order, speed_variance_limit=speed_variance_limit, start_rows=rows
        )
    finally:
        case.optimize = optimize
    values = result.values
    write(
        f"{label}: optimize took {seconds[0]:.1f} s, converged {result.converged} after "
        f"{result.iteration_count} iterations ({result.message})"
    )
    write(
        f"  largest distance from the circle {np.max(case.distance_from_the_loop(result)):.3e} m, "
        f"current off by {float(values['coil_currents'][0]) / case.LOOP_CURRENT - 1.0:.1e}, "
        f"flux over its start {float(values['squared_flux']) / flux_at_start:.2e}, "
        f"speed variance {float(values['speed_variance']):.3e}"
    )
    write(f"  multipliers {result.multipliers}")
    write(f"  ranges {result.multiplier_ranges}")


def other_starts(case: ModuleType, curve_order: int) -> None:
    """Run the recovery from six starts beside the one that section 16.2 fixes.

    Parameters
    ----------
    case : ModuleType
        The module of the tests.
    curve_order : int
        The order of the coil, 1 or 2.
    """
    rows = start_rows(case, curve_order)
    changed = slice(0, 2) if curve_order == 1 else slice(3, 5)
    for kind in ("roundings", "percent"):
        for seed in (1, 2, 3):
            random = np.random.default_rng(seed)
            if kind == "roundings":
                factor = 1.0 + random.integers(-8, 9, size=(2, 3)) * np.finfo(np.float64).eps
            else:
                factor = 1.0 + 0.01 * random.uniform(-1.0, 1.0, size=(2, 3))
            moved = rows.copy()
            moved[changed] *= factor
            report(case, f"order {curve_order}, {kind}, seed {seed}", curve_order, moved, None)


def curvatures(case: ModuleType) -> None:
    """Print the eigenvalues of the second derivatives of the squared flux at the loops.

    Parameters
    ----------
    case : ModuleType
        The module of the tests.
    """
    assembly = case.loop_assembly(case.LOOP_TARGET)
    for curve_order in (1, 2):
        row_count = 2 * curve_order + 1
        loop = np.zeros((row_count, 3))
        loop[:3] = case.LOOP
        is_varied = np.ones((row_count, 3), dtype=bool)
        # The entry that the recovery holds: the x component of the sine row.
        is_varied[1, 0] = False
        places = np.flatnonzero(is_varied.ravel())

        def flux(
            scaled: jax.Array,
            loop: NDArray[np.float64] = loop,
            places: NDArray[np.intp] = places,
            row_count: int = row_count,
        ) -> jax.Array:
            """Squared flux of a coil beside the loop, in T^2 m^2.

            Parameters
            ----------
            scaled : jax.Array
                The change of each varied coefficient over the distance between its
                limits, and last that of the current.
            loop : NDArray[np.float64]
                The coefficients of the loop, in m.
            places : NDArray[np.intp]
                Where the varied coefficients are among all of them.
            row_count : int
                The number of rows of coefficients.

            Returns
            -------
            jax.Array
                The squared flux, a scalar.
            """
            coefficients = jnp.asarray(loop.ravel()).at[places].add(COEFFICIENT_SPAN * scaled[:-1])
            current = case.LOOP_CURRENT + CURRENT_SPAN * scaled[-1]
            inputs = {
                **case.RECOVERY_FIXED_INPUTS,
                "coil_set_coefficients": coefficients.reshape(1, row_count, 3),
                "coil_currents": jnp.stack([current]),
            }
            squared_flux: jax.Array = assembly.evaluate(inputs)["squared_flux"]
            return squared_flux

        hessian = np.asarray(jax.hessian(flux)(jnp.zeros(places.size + 1)))
        eigenvalues = np.linalg.eigvalsh(hessian)
        ratios = ", ".join(f"{ratio:.2e}" for ratio in eigenvalues / eigenvalues[-1])
        write(f"order {curve_order}, {places.size + 1} variables: {ratios}")


def recorded_recovery(
    case: ModuleType, curve_order: int, speed_variance_limit: float | None
) -> tuple[bforge.OptimizationResult, float, dict[str, object]]:
    """Run one recovery and keep what the two stages of ``optimize`` did.

    Parameters
    ----------
    case : ModuleType
        The module of the tests.
    curve_order : int
        The order of the coil, 1 or 2.
    speed_variance_limit : float | None
        The largest ``speed_variance`` allowed, or no such constraint.

    Returns
    -------
    tuple[bforge.OptimizationResult, float, dict[str, object]]
        The result, the squared flux at the start, in T^2 m^2, and a record: the scaled
        problem, the scale of the squared flux, the point that the first stage handed
        to the refinement, what the refinement returned, and the number of iterations
        and the message of the first stage.
    """
    record: dict[str, object] = {}
    refine, run = optimization.refine, optimization._run

    def recording_refine(
        problem: _active_set.ScaledProblem,
        point: NDArray[np.float64],
        objective_scale: float,
        step_limit: int,
    ) -> _active_set.Refinement:
        """Call the refinement and keep its arguments and its result."""
        refinement = refine(problem, point, objective_scale, step_limit)
        record.update(
            problem=problem, objective_scale=objective_scale, handed=point, refinement=refinement
        )
        return refinement

    def recording_run(
        problem: _active_set.ScaledProblem,
        point: NDArray[np.float64],
        objective_scale: float,
        iteration_limit: int,
    ) -> object:
        """Call the first stage and keep how it ended."""
        solution = run(problem, point, objective_scale, iteration_limit)
        record.update(solver_iterations=int(solution.nit), solver_message=str(solution.message))
        return solution

    optimization.refine, optimization._run = recording_refine, recording_run
    try:
        result, flux_at_start = case.recover_the_loop(
            curve_order, speed_variance_limit=speed_variance_limit
        )
    finally:
        optimization.refine, optimization._run = refine, run
    return result, flux_at_start, record


def uneven_parameter_directions(
    coefficients: NDArray[np.float64], is_varied: NDArray[np.bool_]
) -> NDArray[np.float64]:
    """Give the directions along which the parameter of a coil of order 2 runs unevenly.

    Parameters
    ----------
    coefficients : NDArray[np.float64]
        The coefficients of the coil, in m, of shape ``(5, 3)``.
    is_varied : NDArray[np.bool_]
        Which coefficients the recovery varies, of the same shape.

    Returns
    -------
    NDArray[np.float64]
        Two columns, one for the cosine and one for the sine of the curve parameter
        ``phi``: the change of the varied coefficients, and a zero for the current, when
        the parameter is replaced by itself plus a small multiple of that function. To
        first order the position then changes by its derivative times the function, and
        the column is the curve of order 2 that is closest to that change.
    """
    parameter = 2.0 * np.pi * np.arange(256) / 256
    harmonics = np.stack(
        [
            np.ones_like(parameter),
            np.sin(parameter),
            np.cos(parameter),
            np.sin(2.0 * parameter),
            np.cos(2.0 * parameter),
        ],
        axis=1,
    )
    velocity = np.asarray(_curve_derivative(coefficients, parameter.size, 1))
    columns = []
    for weight in (np.cos(parameter), np.sin(parameter)):
        closest, *_ = np.linalg.lstsq(harmonics, velocity * weight[:, None], rcond=None)
        columns.append(np.append(closest[is_varied], 0.0))
    return np.stack(columns, axis=1)


def moves_of_the_model(record: dict[str, object], expansion: object) -> None:
    """Print the moves that the model of the refinement has at a point that nothing holds.

    Parameters
    ----------
    record : dict[str, object]
        The record of `recorded_recovery`.
    expansion : object
        The problem and its derivatives at the point, as the refinement expands them.
    """
    problem, scale = record["problem"], record["objective_scale"]
    working = _active_set._working_set(expansion)
    held = int(np.sum(~working.is_free)) + int(np.sum(working.is_active))
    write(f"  limits and constraints that hold the point: {held}")
    release = _active_set._release(expansion, working, 0)
    write(
        f"  the model has {len(release.ways)} moves and "
        f"{len(release.solution.level_directions)} directions that it counts as level"
    )
    for move, reach in release.ways:
        curvature = float(move @ release.solution.hessian @ move)
        slope = float(release.solution.slope @ move)
        write(
            f"  move of largest component {np.max(np.abs(move)):.3f}: slope {slope:.2e}, "
            f"curvature {curvature:.2e}, of which the constraints allow {reach:.2e} to first order"
        )
        for fraction in dict.fromkeys((1.0, reach, 0.01 * reach)):
            trial = jnp.asarray(expansion.point + fraction * move)
            value = float(problem.objective_and_gradient(trial)[0]) / scale
            margin = float(np.min(np.asarray(problem.margins(trial))))
            write(
                f"    at {fraction:.2e} of it the model predicts "
                f"{fraction * slope + 0.5 * fraction**2 * curvature:.2e}, the squared flux "
                f"changes by {value - expansion.value:.2e}, the smallest margin is {margin:.2e}"
            )


def end_of_search(case: ModuleType, curve_order: int, speed_variance_limit: float | None) -> None:
    """Run a recovery at the order 2 and print where it ends, as the refinement sees it.

    Parameters
    ----------
    case : ModuleType
        The module of the tests.
    curve_order : int
        The order of the coil, which must be 2.
    speed_variance_limit : float | None
        The largest ``speed_variance`` allowed, or no such constraint.
    """
    result, flux_at_start, record = recorded_recovery(case, curve_order, speed_variance_limit)
    refinement = record["refinement"]
    write(f"converged {result.converged}: {result.message}")
    largest_move = np.max(np.abs(refinement.point - record["handed"]))
    flux_ratio = float(result.values["squared_flux"]) / flux_at_start
    write(
        f"  first stage: {record['solver_iterations']} iterations, {record['solver_message']}; "
        f"refinement: {refinement.step_count} steps, which moved a variable by at most "
        f"{largest_move:.2e} of the distance between its limits"
    )
    write(
        f"  squared flux over its start {flux_ratio:.2e}, "
        f"speed variance {float(result.values['speed_variance']):.4e}"
    )
    expansion = _active_set._expand(record["problem"], refinement.point, record["objective_scale"])
    write(
        f"  scaled squared flux {expansion.value:.2e}, taken as known within "
        f"{_active_set._VALUE_NOISE * expansion.value_terms:.2e}; largest component of its "
        f"gradient {np.max(np.abs(expansion.gradient)):.2e}"
    )
    write(f"  scaled margins of the constraints: {np.array2string(expansion.margins, precision=3)}")
    eigenvalues, eigenvectors = np.linalg.eigh(expansion.hessian)
    listed = ", ".join(f"{eigenvalue:.2e}" for eigenvalue in eigenvalues)
    write(f"  eigenvalues of the second derivatives of the scaled squared flux: {listed}")
    moves_of_the_model(record, expansion)

    is_varied = np.ones((5, 3), dtype=bool)
    is_varied[1, 0] = False
    coefficients = np.asarray(result.values["coil_set_coefficients"][0])
    uneven, _ = np.linalg.qr(uneven_parameter_directions(coefficients, is_varied))
    cosines = np.linalg.svd(uneven.T @ eigenvectors[:, :2], compute_uv=False)
    write(
        "  cosines of the angles between the two lowest eigenvectors and the two directions of "
        f"an uneven parameter: {cosines[0]:.6f}, {cosines[1]:.6f}"
    )
    assembly = case.loop_assembly(case.LOOP_TARGET)
    lowest = eigenvectors[:, 0] / np.max(np.abs(eigenvectors[:, 0]))
    for step in (-1e-2, -1e-3, 1e-3, 1e-2):
        moved = coefficients.copy()
        moved[is_varied] += COEFFICIENT_SPAN * step * lowest[:-1]
        current = float(result.values["coil_currents"][0]) + CURRENT_SPAN * step * lowest[-1]
        values = assembly.evaluate(
            {
                **case.RECOVERY_FIXED_INPUTS,
                "coil_set_coefficients": moved[None],
                "coil_currents": np.array([current]),
            }
        )
        write(
            f"  {step:+.0e} of the distance between the limits along the lowest: squared flux "
            f"over its start {float(values['squared_flux']) / flux_at_start:.2e}, speed variance "
            f"{float(values['speed_variance']):.2e}"
        )


def pinned_recovery(case: ModuleType) -> None:
    """Run the recovery at the order 2 with the first harmonics of the speed held at zero.

    Parameters
    ----------
    case : ModuleType
        The module of the tests.
    """
    parameter = 2.0 * np.pi * np.arange(case.POINT_COUNT) / case.POINT_COUNT

    def speed_harmonic(weight: NDArray[np.float64]) -> bforge.assembly.ModelFunction:
        """Give the model of the mean of the speed times a weight, over the mean speed."""

        def model(coil_set_coefficients: jax.Array) -> jax.Array:
            """Mean of the speed of the coil times the weight, over its mean speed."""
            speed = _norm(_curve_derivative(coil_set_coefficients[0], case.POINT_COUNT, 1))
            return jnp.mean(speed * weight) / jnp.mean(speed)

        return model

    assembly = bforge.stellarator_coils(
        1,
        case.POINT_COUNT,
        case.SIDE_POINT_COUNT,
        case.TORUS,
        *case.TORUS_GRID,
        target_normal_field=case.LOOP_TARGET,
        extra_models={
            "speed_cosine": speed_harmonic(np.cos(parameter)),
            "speed_sine": speed_harmonic(np.sin(parameter)),
        },
    )
    loop = np.zeros((1, 5, 3))
    loop[0, :3] = case.LOOP
    lower = loop + case.COEFFICIENT_LIMITS[0]
    upper = loop + case.COEFFICIENT_LIMITS[1]
    lower[0, 1, 0] = upper[0, 1, 0] = 0.0
    start = {
        "coil_set_coefficients": start_rows(case, 2)[None],
        "coil_currents": np.array([case.START_CURRENT]),
    }
    at_start = assembly.evaluate({**case.RECOVERY_FIXED_INPUTS, **start})
    began = time.perf_counter()
    result = bforge.optimize(
        assembly,
        "squared_flux",
        {
            "coil_set_coefficients": (lower, upper),
            "coil_currents": (
                np.array([case.CURRENT_LIMITS[0]]),
                np.array([case.CURRENT_LIMITS[1]]),
            ),
        },
        fixed=case.RECOVERY_FIXED_INPUTS,
        constraints=(
            *case.RECOVERY_CONSTRAINTS,
            bforge.equal_to("speed_cosine", 0.0),
            bforge.equal_to("speed_sine", 0.0),
        ),
        start=start,
    )
    seconds = time.perf_counter() - began
    values = result.values
    flux_ratio = float(values["squared_flux"]) / float(at_start["squared_flux"])
    write(
        f"order 2, first harmonics of the speed held: optimize took {seconds:.1f} s, converged "
        f"{result.converged} after {result.iteration_count} iterations ({result.message})"
    )
    write(
        f"  largest distance from the circle {np.max(case.distance_from_the_loop(result)):.3e} m, "
        f"current off by {float(values['coil_currents'][0]) / case.LOOP_CURRENT - 1.0:.1e}, "
        f"flux over its start {flux_ratio:.2e}, "
        f"speed variance {float(values['speed_variance']):.3e}"
    )
    write(f"  multipliers {result.multipliers}")
    write(f"  ranges {result.multiplier_ranges}")


def main(arguments: list[str]) -> None:
    """Run what the arguments ask for.

    Parameters
    ----------
    arguments : list[str]
        ``recover`` or ``end`` with an order and, optionally, a limit of the variance of
        the speed, ``starts`` with an order, ``curvatures`` or ``pinned``.
    """
    case = load_case()
    if arguments[:1] == ["recover"] and len(arguments) in (2, 3):
        curve_order = int(arguments[1])
        limit = float(arguments[2]) if len(arguments) == 3 else None
        label = f"order {curve_order}" + ("" if limit is None else f", variance at most {limit:g}")
        report(case, label, curve_order, start_rows(case, curve_order), limit)
    elif arguments[:1] == ["starts"] and len(arguments) == 2:
        other_starts(case, int(arguments[1]))
    elif arguments == ["curvatures"]:
        curvatures(case)
    elif arguments[:2] == ["end", "2"] and len(arguments) in (2, 3):
        end_of_search(case, 2, float(arguments[2]) if len(arguments) == 3 else None)
    elif arguments == ["pinned"]:
        pinned_recovery(case)
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
