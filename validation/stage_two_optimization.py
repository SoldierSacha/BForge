r"""Optimize the coils of the published stage-two case with ``optimize``, and time the run.

Section 19 of ``docs/validation.md`` has the case, its tolerances and what this prints.
Run it from the root of the repository::

    uv run python -W ignore validation/stage_two_optimization.py start
    uv run python -W ignore validation/stage_two_optimization.py cost
    .venv/bin/python -W ignore validation/stage_two_optimization.py optimize 6000 5
    uv run python -W ignore validation/stage_two_optimization.py steps
    uv run python -W ignore validation/stage_two_optimization.py second_derivatives
    uv run python -W ignore validation/stage_two_optimization.py second_derivatives 23b989f

The boundary is that of ``validation/data/input.LandremanPaul2021_QA``, on 32 by 32
points of half a field period. The coils are four of order 16 in half a field period,
with 160 points each, which start as the circles of the published optimization of
F. Wechsung et al. (PNAS 119, e2202084119 (2022)). ``optimize`` minimizes
``relative_squared_flux`` of ``stellarator_coils`` with the sum of the lengths at most
18.009729 m, ``bend_radius`` at least 0.2 m, ``coil_coil_distance`` at least 0.1 m and
``speed_variance`` at most 1e-6. The variables are the coefficients of the coils, but
for one of each coil that equal limits hold, and the currents of the second, the third
and the fourth coil: 395 in all.

``start`` prints the problem at its start: the number of variables, the coefficient of
each coil that is held with what a shift of the origin of the curve parameter does to
it, the flux and the constrained quantities, and the flux with every origin moved.
``cost`` evaluates each function that ``optimize`` calls three times at the start, and
makes one expansion of the refinement, and prints their times and the memory of the
process, without optimizing. ``optimize`` takes the iteration limit and the largest
number of steps of the refinement, and makes the one call of ``optimize``. That
function gives its refinement the iteration limit less the iterations of its first
stage, and a step costs a set of second derivatives, which for this flux was 20 minutes
when the run of section 19.2 was made and is under a minute since issue 82: the
refinement is given the smaller of the two numbers of steps. The first
stage, the refinement, its expansions and the trials of its moves are wrapped to record
them, and nothing else of ``optimize`` is changed. The script prints what the call
returns, the iterations and the time of its first stage, the steps, the evaluations of
the second derivatives and the time of its refinement, and the largest memory footprint
of the process. Where the refinement asks whether the point is a minimum once the bounds
that hold it weakly are released, the script prints the least curvature that decides it,
the same with the multipliers of those bounds at zero, and what share of them is enough.
At the points where the minimized quantity was evaluated for the moves that were refused,
it prints how often that rises, and by how much of what the model with every bound kept
says. It keeps the coils in ``output/stage_two_optimization/``, which git
ignores, with a line for every point that the refinement expands, and stops if a run
is kept there already. ``steps`` reads those lines and prints how far each step of the
refinement moved the variables, the points of the coils and the coils themselves, and
what the model of the refinement has along the move of each step.

``second_derivatives`` evaluates once, at the start, the second derivatives of the flux
that ``optimize`` hands its refinement, prints the time and the memory, and keeps the
matrix beside the coils. With a revision it does so with ``optimize`` of the package as
it was at that revision, which ``validation/optimizer_before_after.py`` writes below
``output/optimizer_before_after/``, on the assembly of the package that is checked out,
and then compares the matrix with the one kept of the package checked out: it prints how
many entries differ, the largest difference over the largest entry and how far each
matrix is from its transpose, and fails beyond the tolerance of section 13.6. Beside
each matrix it keeps the number of variables at a time along which it was taken, and
it stops if the two numbers are the same, or if the matrix kept of the package checked
out is not of the working tree as it is. The two are evaluated in two processes, so
that the memory of one is not added to the other's.

The times are those of the machine, and the footprint is read from macOS: elsewhere it
is printed as ``nan``. It is no test: like the batteries of the optimizer it imports
``bforge``, with private functions of ``bforge.optimization`` and
``bforge._active_set`` for what ``optimize`` does not return.
"""

import ctypes
import dataclasses
import hashlib
import importlib.util
import itertools
import json
import os
import re
import sys
import time
import types
from collections.abc import Callable
from pathlib import Path
from typing import Any

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

import bforge
from bforge import _active_set, optimization

FloatArray = NDArray[np.float64]

REPOSITORY = Path(__file__).resolve().parent.parent
BOUNDARY_FILE = REPOSITORY / "validation" / "data" / "input.LandremanPaul2021_QA"
BOUNDARY_FILE_SHA_256 = "4c6ba4bc391a69b5b6a5e84ff82df9b0ce92e20c42f2a47f89a9283fd5bc3458"
# One line of the file gives the two coefficients of a term, the toroidal order first.
BOUNDARY_TERM = re.compile(
    r"RBC\(\s*(-?\d+),\s*(\d+)\)\s*=\s*(\S+),\s*ZBS\(\s*(-?\d+),\s*(\d+)\)\s*=\s*(\S+)"
)
KEPT = REPOSITORY / "output" / "stage_two_optimization"

FIELD_PERIOD_COUNT = 2
ANGLE_POINT_COUNT = 32
COIL_COUNT = 4
CURVE_ORDER = 16
COIL_POINT_COUNT = 160
SIDE_POINT_COUNT = 3
# The starting circles, in m, and the current of each coil at the start, in A.
COIL_MAJOR_RADIUS = 1.1
COIL_RADIUS = 0.6
COIL_CURRENT = 1.0e5
# The row and the component of the coefficient of each coil that equal limits hold: the
# z component of the first cosine row.
HELD_ROW = 2
HELD_COMPONENT = 2
# A coefficient of the harmonic n may leave its start by this over n, in m, and the
# constant by this.
COEFFICIENT_HALF_SPAN = 1.0
# The limits of the three currents that vary, in A. The first current is held.
CURRENT_LIMITS = (0.5e5, 1.5e5)
# The four bounds: m, m, m and dimensionless.
LENGTH_LIMIT = 18.009729
BEND_RADIUS_LIMIT = 0.2
COIL_DISTANCE_LIMIT = 0.1
SPEED_VARIANCE_LIMIT = 1.0e-6
# The inputs that are not varied. The flux and the four constrained quantities depend
# on the smoothing length alone.
FIXED_INPUTS: dict[str, float] = {
    "winding_pack_width": 0.06,
    "winding_pack_ratio": 1.5,
    "winding_pack_rotation": 0.0,
    "tape_width": 0.004,
    "smoothing_length": 1.0e-3,
    "smoothing_force_per_length": 1.0e3,
    "smoothing_field_strength": 1.0e-3,
    "smoothing_strain": 1.0e-6,
}
CONSTRAINTS = (
    bforge.at_most("coil_set_length", LENGTH_LIMIT),
    bforge.at_least("bend_radius", BEND_RADIUS_LIMIT),
    bforge.at_least("coil_coil_distance", COIL_DISTANCE_LIMIT),
    bforge.at_most("speed_variance", SPEED_VARIANCE_LIMIT),
)
PROBLEM_FUNCTIONS = (
    "objective_and_gradient",
    "objective_hessian",
    "margins",
    "margins_jacobian",
    "margins_hessian",
)
# Two sets of second derivatives of the flux agree if no entry differs by more than
# this fraction of the largest entry.
SECOND_DERIVATIVES_TOLERANCE = 1.0e-12
GIGABYTE = 1.0e9
# The flavour ``RUSAGE_INFO_V4`` of ``proc_pid_rusage`` of macOS.
RESOURCE_USAGE_FLAVOR = 4
# Places of the resident size, the footprint and the largest footprint of a process
# among the 64-bit numbers of the ``rusage_info_v4`` of macOS.
RESIDENT_PLACE = 6
FOOTPRINT_PLACE = 7
LARGEST_FOOTPRINT_PLACE = 28


def write(line: str) -> None:
    """Write one line to the standard output.

    Parameters
    ----------
    line : str
        The line, without its end.
    """
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


class _ResourceUsage(ctypes.Structure):
    """The ``rusage_info_v4`` of macOS: an identifier, then 35 numbers of 64 bits."""

    _fields_ = (("identifier", ctypes.c_uint8 * 16), ("numbers", ctypes.c_uint64 * 35))


def memory() -> dict[str, float]:
    """Read the memory of this process from macOS.

    Returns
    -------
    dict[str, float]
        The resident size, the footprint, which counts what macOS has compressed or
        swapped out, and the largest footprint since the process began, in GB. Each is
        ``nan`` on another system.
    """
    names = {
        "resident": RESIDENT_PLACE,
        "footprint": FOOTPRINT_PLACE,
        "largest_footprint": LARGEST_FOOTPRINT_PLACE,
    }
    if sys.platform != "darwin":
        return dict.fromkeys(names, float("nan"))
    usage = _ResourceUsage()
    library = ctypes.CDLL("/usr/lib/libproc.dylib")
    if library.proc_pid_rusage(os.getpid(), RESOURCE_USAGE_FLAVOR, ctypes.byref(usage)) != 0:
        return dict.fromkeys(names, float("nan"))
    return {name: usage.numbers[place] / GIGABYTE for name, place in names.items()}


def boundary_coefficients() -> FloatArray:
    """Read the boundary from the lines ``RBC(n, m)`` and ``ZBS(n, m)`` of its file.

    Returns
    -------
    FloatArray
        The coefficients, in m, of shape ``(6, 11, 2)``: entry ``[m, n + 5]`` holds the
        two of the poloidal order ``m`` and the toroidal order ``n``, as
        ``surface_position`` takes them.

    Raises
    ------
    RuntimeError
        If the file is not the one that section 14.2 of ``docs/validation.md`` names.
    """
    if hashlib.sha256(BOUNDARY_FILE.read_bytes()).hexdigest() != BOUNDARY_FILE_SHA_256:
        raise RuntimeError(f"{BOUNDARY_FILE} is not the file of section 14.2")
    coefficients = np.zeros((6, 11, 2))
    for toroidal, poloidal, radius, _, _, height in BOUNDARY_TERM.findall(
        BOUNDARY_FILE.read_text()
    ):
        coefficients[int(poloidal), int(toroidal) + 5] = [float(radius), float(height)]
    return coefficients


def coils_assembly() -> bforge.Assembly:
    """Assemble the coils of the case.

    Returns
    -------
    bforge.Assembly
        ``stellarator_coils`` with two field periods, 160 points on a coil and the
        boundary on 32 by 32 points of half a field period.
    """
    return bforge.stellarator_coils(
        FIELD_PERIOD_COUNT,
        COIL_POINT_COUNT,
        SIDE_POINT_COUNT,
        boundary_coefficients(),
        ANGLE_POINT_COUNT,
        ANGLE_POINT_COUNT,
    )


def starting_coils() -> FloatArray:
    """Give the coefficients of the four starting coils of half a field period.

    Returns
    -------
    FloatArray
        The coefficients, in m, of shape ``(4, 33, 3)``. Each coil is a circle of radius
        0.6 m about a point at the major radius 1.1 m and the toroidal angle
        ``(i + 1/2) pi / 8``, in the plane through the axis there. Its height is 0.6 m
        times the sine of the curve parameter, as in the published optimization, so
        that the current flows up the leg that is away from the axis.
    """
    toroidal_angle = (np.arange(COIL_COUNT) + 0.5) * np.pi / (FIELD_PERIOD_COUNT * COIL_COUNT)
    radial = np.stack(
        [np.cos(toroidal_angle), np.sin(toroidal_angle), np.zeros(COIL_COUNT)], axis=1
    )
    coefficients = np.zeros((COIL_COUNT, 2 * CURVE_ORDER + 1, 3))
    coefficients[:, 0] = COIL_MAJOR_RADIUS * radial
    coefficients[:, 1, 2] = COIL_RADIUS
    coefficients[:, 2] = COIL_RADIUS * radial
    return coefficients


def harmonic_of_each_row() -> NDArray[np.intp]:
    """Give the harmonic of each row of the coefficients of a coil.

    Returns
    -------
    NDArray[np.intp]
        0 for the constant, then each harmonic twice, for its sine and its cosine row.
    """
    harmonic: NDArray[np.intp] = (np.arange(2 * CURVE_ORDER + 1) + 1) // 2
    return harmonic


def parameter_grid(coil_count: int, point_count: int) -> FloatArray:
    """Give evenly spaced curve parameters, the same for every coil.

    Parameters
    ----------
    coil_count : int
        The number of coils.
    point_count : int
        The number of parameters of a coil.

    Returns
    -------
    FloatArray
        The parameters ``2 pi k / point_count``, in rad, of shape
        ``(coil_count, point_count)``.
    """
    grid: FloatArray = np.tile(2.0 * np.pi * np.arange(point_count) / point_count, (coil_count, 1))
    return grid


def variables() -> dict[str, tuple[FloatArray, FloatArray]]:
    """Give the limits of the coefficients and of the currents.

    Returns
    -------
    dict[str, tuple[FloatArray, FloatArray]]
        The lower and the upper limit of ``coil_set_coefficients``, in m, and of
        ``coil_currents``, in A. The limits of the held coefficient of each coil are
        equal, at its starting value, and so are those of the first current.
    """
    start = starting_coils()
    half_span = COEFFICIENT_HALF_SPAN / np.maximum(harmonic_of_each_row(), 1)[None, :, None]
    half_span = half_span * np.ones_like(start)
    half_span[:, HELD_ROW, HELD_COMPONENT] = 0.0
    lower_current = np.full(COIL_COUNT, CURRENT_LIMITS[0])
    upper_current = np.full(COIL_COUNT, CURRENT_LIMITS[1])
    lower_current[0] = upper_current[0] = COIL_CURRENT
    return {
        "coil_set_coefficients": (start - half_span, start + half_span),
        "coil_currents": (lower_current, upper_current),
    }


def starting_values() -> dict[str, FloatArray]:
    """Give where the variables start.

    Returns
    -------
    dict[str, FloatArray]
        The starting circles, in m, and 100 kA in each coil.
    """
    return {
        "coil_set_coefficients": starting_coils(),
        "coil_currents": np.full(COIL_COUNT, COIL_CURRENT),
    }


def varied_count() -> int:
    """Count the entries of the variables whose limits differ.

    Returns
    -------
    int
        The number of variables of the optimization.
    """
    return sum(int(np.sum(upper > lower)) for lower, upper in variables().values())


def run_optimize(
    iteration_limit: int, optimize: Callable[..., bforge.OptimizationResult] = bforge.optimize
) -> bforge.OptimizationResult:
    """Make the call of ``optimize`` of the case.

    Parameters
    ----------
    iteration_limit : int
        The largest number of iterations of the first stage and steps of the refinement
        together.
    optimize : Callable[..., bforge.OptimizationResult]
        The function to call: ``optimize`` of the package that is checked out, or of
        the package of a revision.

    Returns
    -------
    bforge.OptimizationResult
        What ``optimize`` returns.
    """
    return optimize(
        coils_assembly(),
        "relative_squared_flux",
        variables(),
        fixed=FIXED_INPUTS,
        constraints=CONSTRAINTS,
        start=starting_values(),
        iteration_limit=iteration_limit,
    )


def coils_of(point: FloatArray) -> tuple[FloatArray, FloatArray]:
    """Turn the scaled variables of ``optimize`` into coils and currents.

    Parameters
    ----------
    point : FloatArray
        The scaled variables, each from 0 to 1 between its limits: the varied
        coefficients in their order, then the three varied currents.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        The coefficients, in m and of shape ``(4, 33, 3)``, and the currents, in A.
    """
    limits = variables()
    values = []
    first = 0
    for lower, upper in limits.values():
        flat = lower.ravel().copy()
        places = np.flatnonzero((upper > lower).ravel())
        span = (upper - lower).ravel()[places]
        flat[places] += point[first : first + places.size] * span
        first += places.size
        values.append(flat.reshape(lower.shape))
    return values[0], values[1]


def shifted_origin(coefficients: FloatArray, shift: float) -> FloatArray:
    """Give the coefficients of the same coils with the origin of their parameter moved.

    Parameters
    ----------
    coefficients : FloatArray
        The coefficients of the coils, in m, of shape ``(C, M, 3)``.
    shift : float
        The curve parameter of the new origin, in rad.

    Returns
    -------
    FloatArray
        The coefficients of the curves ``r(phi + shift)``, in m: the sine and the
        cosine row of the harmonic ``n`` are turned into each other by the angle
        ``n shift``.
    """
    harmonic = harmonic_of_each_row()[1::2]
    cosine = np.cos(harmonic * shift)[None, :, None]
    sine = np.sin(harmonic * shift)[None, :, None]
    shifted = coefficients.copy()
    shifted[:, 1::2] = cosine * coefficients[:, 1::2] - sine * coefficients[:, 2::2]
    shifted[:, 2::2] = sine * coefficients[:, 1::2] + cosine * coefficients[:, 2::2]
    return shifted


def show_start() -> None:
    """Print the problem at its start."""
    limits = variables()
    start = starting_values()
    coefficients = start["coil_set_coefficients"]
    lower, upper = limits["coil_set_coefficients"]
    lower_current, upper_current = limits["coil_currents"]
    write(
        f"{varied_count()} variables: {int(np.sum(upper > lower))} coefficients and "
        f"{int(np.sum(upper_current > lower_current))} currents"
    )
    write(f"held coefficients, as coil, row and component: {np.argwhere(upper == lower).tolist()}")
    step = 1.0e-6
    rate = (shifted_origin(coefficients, step) - shifted_origin(coefficients, -step)) / (2 * step)
    for coil in range(COIL_COUNT):
        height = coefficients[coil, :, 2]
        others = np.delete(height, 1)
        write(
            f"coil {coil}: z of the first sine row {float(height[1])!r} m, largest other z "
            f"coefficient {float(np.max(np.abs(others)))!r} m, held coefficient "
            f"{float(height[HELD_ROW])!r} m, which a shift of the origin changes by "
            f"{rate[coil, HELD_ROW, HELD_COMPONENT]:.6f} m/rad"
        )
    assembly = coils_assembly()
    values = assembly.evaluate({**FIXED_INPUTS, **start})
    for name in ("relative_squared_flux", *(constraint.quantity for constraint in CONSTRAINTS)):
        write(f"{name} at the start: {float(values[name])!r}")
    moved = shifted_origin(coefficients, 0.3)
    same = assembly.evaluate({**FIXED_INPUTS, **start, "coil_set_coefficients": moved})
    write(
        "with the origin of every coil moved by 0.3 rad the held coefficients are "
        f"{moved[:, HELD_ROW, HELD_COMPONENT].tolist()} m and relative_squared_flux is "
        f"{float(same['relative_squared_flux'])!r}"
    )


def show_cost() -> None:
    """Print the time of each function that ``optimize`` calls, at the start."""

    def measure(
        problem: _active_set.ScaledProblem,
        point: FloatArray,
        objective_scale: float,
        iteration_limit: int,
    ) -> object:
        """Time the functions of the scaled problem in the place of the first stage.

        Parameters
        ----------
        problem : _active_set.ScaledProblem
            The scaled problem that ``optimize`` has built.
        point : FloatArray
            The scaled variables at the start.
        objective_scale : float
            The scale of the minimized quantity, in m^2.
        iteration_limit : int
            The iterations that the first stage would have.

        Returns
        -------
        object
            The start, as the end point of a first stage of one iteration.
        """
        write(
            f"{point.size} scaled variables, objective scale {objective_scale!r} m^2, "
            f"{iteration_limit} iterations for the first stage"
        )
        jax_point = jnp.asarray(point)
        for name in PROBLEM_FUNCTIONS:
            seconds = []
            for _ in range(3):
                began = time.perf_counter()
                jax.block_until_ready(getattr(problem, name)(jax_point))
                seconds.append(time.perf_counter() - began)
            listed = ", ".join(f"{second:.3f}" for second in seconds)
            write(f"{name}: {listed} s, the first with its compilation; {json.dumps(memory())}")
        began = time.perf_counter()
        _active_set._expand(problem, point, objective_scale)
        write(f"one expansion of the refinement: {time.perf_counter() - began:.2f} s")
        return types.SimpleNamespace(x=point, nit=1)

    kept = (optimization._run, optimization.refine)
    optimization._run, optimization.refine = measure, no_refinement
    began = time.perf_counter()
    try:
        run_optimize(2)
    finally:
        optimization._run, optimization.refine = kept
    write(f"in all {time.perf_counter() - began:.1f} s; {json.dumps(memory())}")


def no_refinement(
    problem: _active_set.ScaledProblem,
    point: FloatArray,
    objective_scale: float,
    step_limit: int,
) -> _active_set.Refinement:
    """Return the point as it is, in the place of the refinement.

    Parameters
    ----------
    problem : _active_set.ScaledProblem
        The scaled problem.
    point : FloatArray
        The scaled variables.
    objective_scale : float
        The scale of the minimized quantity, in m^2.
    step_limit : int
        The steps that the refinement would have.

    Returns
    -------
    _active_set.Refinement
        The point, not converged, with no step taken.
    """
    write(f"objective scale {objective_scale!r} m^2, {step_limit} steps for the refinement")
    constraint_count = problem.is_equality.size
    return _active_set.Refinement(
        point=point,
        multipliers=np.zeros(constraint_count),
        multiplier_ranges=np.zeros((constraint_count, 2)),
        converged=False,
        step_count=0,
        message="the refinement was not run",
    )


def second_derivatives_file(revision: str | None) -> Path:
    """Give the file that keeps the second derivatives of the flux taken with a package.

    Parameters
    ----------
    revision : str | None
        The revision of the package, or nothing for the package that is checked out.

    Returns
    -------
    Path
        The file, below ``output/stage_two_optimization/``.
    """
    return KEPT / f"second_derivatives_{revision or 'checked_out'}.npy"


def load_runner() -> types.ModuleType:
    """Import ``validation/optimizer_before_after.py``.

    Returns
    -------
    types.ModuleType
        The module, whose ``package_at`` writes the package of a revision and imports
        it beside the package that is checked out, and whose ``working_tree_digest``
        tells one working tree from another.
    """
    specification = importlib.util.spec_from_file_location(
        "optimizer_before_after", REPOSITORY / "validation" / "optimizer_before_after.py"
    )
    if specification is None or specification.loader is None:
        raise RuntimeError("validation/optimizer_before_after.py cannot be imported")
    runner = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(runner)
    return runner


def how_taken(revision: str | None) -> dict[str, Any]:
    """Read how the second derivatives kept of a package were taken.

    Parameters
    ----------
    revision : str | None
        The revision of the package, or nothing for the package that is checked out.

    Returns
    -------
    dict[str, Any]
        The module that took them, the number of variables at a time, and the digest of
        the working tree at that time. Empty if none are kept.
    """
    note = second_derivatives_file(revision).with_suffix(".json")
    if not (note.is_file() and second_derivatives_file(revision).is_file()):
        return {}
    taken: dict[str, Any] = json.loads(note.read_text())
    return taken


def require_the_working_tree() -> None:
    """Stop unless the second derivatives kept of the package checked out are of it as it is."""
    if how_taken(None).get("working_tree") != load_runner().working_tree_digest():
        raise SystemExit(
            "no second derivatives are kept of the working tree as it is: "
            "run second_derivatives without a revision first"
        )


def take_second_derivatives(revision: str | None) -> None:
    """Evaluate the second derivatives of the flux once, at the start, and keep them.

    Parameters
    ----------
    revision : str | None
        The revision whose ``optimize`` builds them, or nothing for the package that is
        checked out.
    """
    runner = load_runner()
    module = optimization if revision is None else runner.package_at(revision)
    batch_sizes: list[int] = []
    take_twice = module._second_derivatives

    def noting(function: Callable[..., Any], batch_size: int) -> Any:
        """Note the number of variables at a time that ``optimize`` asks for.

        Parameters
        ----------
        function : Callable[..., Any]
            The function to differentiate twice.
        batch_size : int
            The number of variables at a time.

        Returns
        -------
        Any
            What ``_second_derivatives`` of the package returns.
        """
        batch_sizes.append(batch_size)
        return take_twice(function, batch_size)

    def evaluate(
        problem: _active_set.ScaledProblem,
        point: FloatArray,
        objective_scale: float,
        iteration_limit: int,
    ) -> object:
        """Evaluate the second derivatives of the flux in the place of the first stage.

        Parameters
        ----------
        problem : _active_set.ScaledProblem
            The scaled problem that ``optimize`` has built.
        point : FloatArray
            The scaled variables at the start.
        objective_scale : float
            The scale of the minimized quantity, in m^2.
        iteration_limit : int
            The iterations that the first stage would have.

        Returns
        -------
        object
            The start, as the end point of a first stage of one iteration.
        """
        write(
            f"{point.size} scaled variables, objective scale {objective_scale!r} m^2, "
            f"{iteration_limit} iterations for the first stage"
        )
        write(f"before the evaluation: {json.dumps(memory())}")
        began = time.perf_counter()
        matrix = np.asarray(problem.objective_hessian(jnp.asarray(point)))
        seconds = time.perf_counter() - began
        write(f"objective_hessian: {seconds:.3f} s with its compilation; {json.dumps(memory())}")
        # The minimized quantity is the first that ``optimize`` asks for.
        taken = {
            "module": module.__file__,
            "variables_at_a_time": batch_sizes[0],
            "working_tree": runner.working_tree_digest(),
        }
        write(f"taken along {batch_sizes[0]} variables at a time by {module.__file__}")
        KEPT.mkdir(parents=True, exist_ok=True)
        np.save(second_derivatives_file(revision), matrix)
        second_derivatives_file(revision).with_suffix(".json").write_text(json.dumps(taken))
        return types.SimpleNamespace(x=point, nit=1)

    kept = (module._run, module.refine, module._second_derivatives)
    module._run, module.refine, module._second_derivatives = evaluate, no_refinement, noting
    try:
        run_optimize(2, module.optimize)
    finally:
        module._run, module.refine, module._second_derivatives = kept


def compare_second_derivatives(revision: str) -> None:
    """Print how the second derivatives of the flux of two packages differ.

    The two are those kept of the package of a revision and of the package checked out,
    in m^2. This fails if an entry is not a number or if two entries differ by more
    than `SECOND_DERIVATIVES_TOLERANCE` of the largest. It stops before that if those
    of the package checked out are not of the working tree as it is, or if the two
    were taken along the same number of variables at a time.

    Parameters
    ----------
    revision : str
        The revision of the first package.
    """
    require_the_working_tree()
    numbers = [how_taken(name)["variables_at_a_time"] for name in (revision, None)]
    write(f"taken along {numbers[0]} variables at a time at {revision}, and along {numbers[1]}")
    if numbers[0] == numbers[1]:
        raise SystemExit("both were taken the same way: nothing is compared")
    matrices = {
        f"at {revision}": np.load(second_derivatives_file(revision)),
        "checked out": np.load(second_derivatives_file(None)),
    }
    first, second = matrices.values()
    if first.shape != second.shape:
        raise SystemExit(f"the two matrices have the shapes {first.shape} and {second.shape}")
    are_numbers = bool(np.all(np.isfinite(first)) and np.all(np.isfinite(second)))
    write(f"two matrices of shape {first.shape}, every entry a number: {are_numbers}")
    if not are_numbers:
        raise SystemExit("an entry of the second derivatives is not a number")
    largest = float(max(np.max(np.abs(first)), np.max(np.abs(second))))
    difference = float(np.max(np.abs(first - second)))
    write(f"{int(np.sum(first != second))} of {first.size} entries differ")
    write(
        f"largest entry {largest!r} m^2, largest difference {difference!r} m^2: "
        f"{difference / largest:.3e} of the largest entry"
    )
    for name, matrix in matrices.items():
        asymmetry = float(np.max(np.abs(matrix - matrix.T)))
        write(
            f"{name}: differs from its transpose by {asymmetry / largest:.3e} of the largest entry"
        )
    if difference > SECOND_DERIVATIVES_TOLERANCE * largest:
        raise SystemExit("the two sets of second derivatives differ beyond the tolerance")


def _is_along(move: FloatArray, step: FloatArray) -> bool:
    """Say whether a move is along a step: the cosine of their angle is above 0.999."""
    sizes = float(np.linalg.norm(move) * np.linalg.norm(step))
    return sizes > 0.0 and abs(float(move @ step)) > 0.999 * sizes


def curvatures_of_a_hold(
    expansion: Any, limit_sign: FloatArray, candidate: Any
) -> dict[str, Any] | None:
    """Say how much a point that some bounds hold weakly leans on their multipliers.

    Parameters
    ----------
    expansion : Any
        The expansion of the scaled problem at the point, of ``bforge._active_set``.
    limit_sign : FloatArray
        For each variable, +1 if it is on its lower limit and -1 otherwise.
    candidate : Any
        The limits and constraints that balance the gradient there.

    Returns
    -------
    dict[str, Any] | None
        How far the point is from where the model is stationary on those and meets every
        constraint that has a multiplier, the constraints that hold it weakly there, how
        many directions are open to first order without them, and for the second
        derivatives of the Lagrangian along those, of a move of length 1 in the scaled
        variables: the least with the multipliers as they are and with those of the weakly
        held constraints at zero, how many are below zero in each, and the share of those
        multipliers from which on none is, or ``nan`` if that takes more than all of them.
        None where there is no such point within tolerance.
    """
    held = _active_set._held_point(expansion, candidate)
    if held is None:
        return None
    model, solution = held
    free, _, tangent = _active_set._open_directions(model, limit_sign, candidate, solution)
    _, is_weak_constraint = _active_set._is_weakly_held(model, limit_sign, solution)
    is_weak = is_weak_constraint & (solution.multipliers != 0.0)

    def curvatures(share: float) -> FloatArray:
        """Give the curvatures with a share of the multipliers of the weakly held bounds."""
        multipliers = np.where(is_weak, share, 1.0) * solution.multipliers
        bent = np.einsum("i,ijk->jk", multipliers, model.margins_hessian)
        along = (model.hessian - bent)[np.ix_(free, free)]
        ascending: FloatArray = np.linalg.eigvalsh(tangent.T @ along @ tangent)
        return ascending

    with_them, without_them = curvatures(1.0), curvatures(0.0)
    enough = float("nan")
    if with_them[0] >= 0.0:
        too_little, enough = 0.0, 1.0
        while enough - too_little > 1.0e-4:
            middle = 0.5 * (too_little + enough)
            if curvatures(middle)[0] >= 0.0:
                enough = middle
            else:
                too_little = middle
    return {
        "distance": float(np.max(np.abs(model.point - expansion.point))),
        "weakly_held": [int(index) for index in np.flatnonzero(is_weak)],
        "directions": int(tangent.shape[1]),
        "least_curvature": float(with_them[0]),
        "negative_count": int(np.sum(with_them < 0.0)),
        "least_curvature_without": float(without_them[0]),
        "negative_count_without": int(np.sum(without_them < 0.0)),
        "share_that_is_enough": enough,
    }


def changes_by_the_whole_set(
    problem: _active_set.ScaledProblem, expansion: Any, points: list[FloatArray]
) -> list[float]:
    """Give what the model of the point, with every bound that holds it, has at other points.

    Parameters
    ----------
    problem : _active_set.ScaledProblem
        The scaled problem.
    expansion : Any
        Its expansion at the point, of ``bforge._active_set``.
    points : list[FloatArray]
        The scaled variables of the other points.

    Returns
    -------
    list[float]
        For each, the change of the minimized quantity over its scale: that of the
        Lagrangian with the multipliers of all the bounds that hold the point, to second
        order, plus those multipliers times what the margins change by.
    """
    multipliers = _active_set._working_set(expansion).base.multipliers
    slope = expansion.gradient - multipliers @ expansion.jacobian
    second = expansion.hessian - np.einsum("i,ijk->jk", multipliers, expansion.margins_hessian)
    changes = []
    for point in points:
        shift = point - expansion.point
        margins = np.asarray(problem.margins(jnp.asarray(point)), dtype=np.float64)
        gained = float(multipliers @ (margins - expansion.margins))
        changes.append(float(slope @ shift + 0.5 * shift @ second @ shift) + gained)
    return changes


class _Recorder:
    """Count and time what the two stages of ``optimize`` do, and keep it."""

    def __init__(self, path: Path, step_cap: int) -> None:
        self.path = path
        self.step_cap = step_cap
        if path.exists() and path.stat().st_size > 0:
            raise SystemExit(f"{path} holds a run: move it away before another")
        self.path.write_text("")
        self.calls: dict[str, int] = dict.fromkeys(PROBLEM_FUNCTIONS, 0)
        self.seconds: dict[str, float] = dict.fromkeys(PROBLEM_FUNCTIONS, 0.0)
        self.record: dict[str, Any] = {}
        self.tried: list[dict[str, Any]] = []
        self.holds: list[dict[str, Any]] = []
        self.began = time.perf_counter()

    def counted(self, problem: _active_set.ScaledProblem) -> _active_set.ScaledProblem:
        """Give the problem with each of its functions counted and timed.

        Parameters
        ----------
        problem : _active_set.ScaledProblem
            The scaled problem of ``optimize``.

        Returns
        -------
        _active_set.ScaledProblem
            The same problem, whose functions add to ``calls`` and ``seconds``.
        """

        def count(name: str) -> Callable[[Any], Any]:
            """Wrap one function of the problem."""
            function = getattr(problem, name)

            def wrapper(point: Any) -> Any:
                """Call the function, wait for its result and keep the time."""
                began = time.perf_counter()
                result = jax.block_until_ready(function(point))
                self.seconds[name] += time.perf_counter() - began
                self.calls[name] += 1
                return result

            return wrapper

        return dataclasses.replace(problem, **{name: count(name) for name in PROBLEM_FUNCTIONS})

    def totals(self) -> dict[str, dict[str, float]]:
        """Give the calls and the seconds of each function so far.

        Returns
        -------
        dict[str, dict[str, float]]
            For each function of the problem, how often it was called and for how long.
        """
        return {
            name: {"calls": self.calls[name], "seconds": self.seconds[name]}
            for name in PROBLEM_FUNCTIONS
        }

    def keep(self, line: dict[str, Any]) -> None:
        """Add one line to the file of the run.

        Parameters
        ----------
        line : dict[str, Any]
            What to keep, which must have a ``kind``.
        """
        with self.path.open("a") as log:
            log.write(json.dumps(line) + "\n")

    def first_stage(self, run: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap the first stage of ``optimize`` so that its iterations and time are kept.

        Parameters
        ----------
        run : Callable[..., Any]
            ``bforge.optimization._run``.

        Returns
        -------
        Callable[..., Any]
            The same with a record of how it ended.
        """

        def wrapper(
            problem: _active_set.ScaledProblem,
            point: FloatArray,
            objective_scale: float,
            iteration_limit: int,
        ) -> Any:
            """Run SLSQP and keep its iterations, its message, its time and its end point."""
            began = time.perf_counter()
            solution = run(self.counted(problem), point, objective_scale, iteration_limit)
            line = {
                "kind": "first stage",
                "seconds": time.perf_counter() - began,
                "iterations": int(solution.nit),
                "iteration_limit": iteration_limit,
                "status": int(solution.status),
                "message": str(solution.message),
                "evaluations": self.totals(),
                "objective_scale": objective_scale,
                "memory": memory(),
                "point": [float(entry) for entry in solution.x],
            }
            self.record["first_stage"] = line
            self.keep(line)
            write(
                f"first stage: {line['iterations']} of {iteration_limit} iterations in "
                f"{line['seconds']:.1f} s, status {line['status']}: {line['message']}"
            )
            return solution

        return wrapper

    def refinement(self, refine: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap the refinement so that its steps, its evaluations and its time are kept.

        Parameters
        ----------
        refine : Callable[..., Any]
            ``bforge.optimization.refine``.

        Returns
        -------
        Callable[..., Any]
            The same with a record of what it did.
        """

        def wrapper(
            problem: _active_set.ScaledProblem,
            point: FloatArray,
            objective_scale: float,
            step_limit: int,
        ) -> _active_set.Refinement:
            """Run the refinement and keep its steps, its message and its time."""
            before = self.totals()
            allowed = min(step_limit, self.step_cap)
            write(f"refinement: {allowed} steps allowed, where optimize gives it {step_limit}")
            self.began = began = time.perf_counter()
            refinement: _active_set.Refinement = refine(
                self.counted(problem), point, objective_scale, allowed
            )
            after = self.totals()
            line = {
                "kind": "refinement",
                "seconds": time.perf_counter() - began,
                "step_limit": allowed,
                "step_limit_of_optimize": step_limit,
                "steps": int(refinement.step_count),
                "converged": bool(refinement.converged),
                "message": refinement.message,
                "evaluations": {
                    name: {key: after[name][key] - before[name][key] for key in after[name]}
                    for name in PROBLEM_FUNCTIONS
                },
                "scaled_multipliers": [float(entry) for entry in refinement.multipliers],
                "tried_at_the_last_point": self.tried,
                "holds": self.holds,
                "memory": memory(),
                "point": [float(entry) for entry in refinement.point],
            }
            self.record["refinement"] = line
            self.keep(line)
            return refinement

        return wrapper

    def expansion(self, expand: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap the expansion of the refinement so that every point it expands is kept.

        Parameters
        ----------
        expand : Callable[..., Any]
            ``bforge._active_set._expand``.

        Returns
        -------
        Callable[..., Any]
            The same with a line for each point: the time, the scaled quantity and the
            margins there, and the moves that were tried at the point before it.
        """

        def wrapper(
            problem: _active_set.ScaledProblem, point: FloatArray, objective_scale: float
        ) -> Any:
            """Expand the problem at a point and keep what the expansion gave."""
            before = self.totals()
            began = time.perf_counter()
            expansion = expand(problem, point, objective_scale)
            after = self.totals()
            self.keep(
                {
                    "kind": "expansion",
                    "at": began - self.began,
                    "seconds": time.perf_counter() - began,
                    "objective_hessian_seconds": after["objective_hessian"]["seconds"]
                    - before["objective_hessian"]["seconds"],
                    "margins_hessian_seconds": after["margins_hessian"]["seconds"]
                    - before["margins_hessian"]["seconds"],
                    "value": float(expansion.value),
                    "margins": [float(margin) for margin in expansion.margins],
                    "tried_before": self.tried,
                    "memory": memory(),
                    "point": [float(entry) for entry in point],
                }
            )
            self.tried = []
            return expansion

        return wrapper

    def trial(self, try_move: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap the trial of a move so that what the model says of each move is kept.

        Parameters
        ----------
        try_move : Callable[..., Any]
            ``bforge._active_set._try_move``.

        Returns
        -------
        Callable[..., Any]
            The same with a note of each move: its largest component, the slope and the
            curvature of the model along it, the largest curvature of the model, what
            part of it was taken, and at every point where the minimized quantity was
            evaluated for it the change found and that of `changes_by_the_whole_set`.
            Several moves can be taken in part at one point: the step is the last of
            them.
        """

        def wrapper(*arguments: Any) -> Any:
            """Try a move and note what the model says of it and what was taken."""
            problem, expansion, objective_scale = arguments[:3]
            move, solution = arguments[4], arguments[6]
            points: list[FloatArray] = []
            changes: list[float] = []

            def noting(point: Any) -> Any:
                """Evaluate the minimized quantity, and note where and how it changed."""
                evaluated = problem.objective_and_gradient(point)
                points.append(np.array(point, dtype=np.float64))
                changes.append(float(evaluated[0]) / objective_scale - expansion.value)
                return evaluated

            trial = try_move(
                dataclasses.replace(problem, objective_and_gradient=noting), *arguments[1:]
            )
            # A note that cannot be made must not end a run of hours.
            try:
                squared_length = max(float(move @ move), 1.0e-300)
                curvatures = np.linalg.eigvalsh(solution.hessian)
                note: dict[str, Any] = {
                    "largest": float(np.max(np.abs(move))),
                    "slope": float(solution.slope @ move),
                    "curvature": float(move @ solution.hessian @ move) / squared_length,
                    "largest_curvature": float(np.max(np.abs(curvatures))),
                    "is_to_stationary_point": _is_along(move, solution.step),
                    "held_constraints": [int(index) for index in np.flatnonzero(arguments[8])],
                    "taken": trial is not None,
                    "changes": changes,
                    "changes_by_the_whole_set": changes_by_the_whole_set(
                        problem, expansion, points
                    ),
                }
                if trial is not None:
                    shift = trial[0] - expansion.point
                    note["taken_share"] = float(shift @ move) / squared_length
                    note["taken_whole"] = bool(trial[1])
            except (np.linalg.LinAlgError, ValueError, FloatingPointError) as error:
                note = {"taken": trial is not None, "error": repr(error)}
            self.tried.append(note)
            return trial

        return wrapper

    def hold(self, find_multipliers: Callable[..., Any]) -> Callable[..., Any]:
        """Wrap the test of a point without the bounds that hold it weakly.

        Parameters
        ----------
        find_multipliers : Callable[..., Any]
            ``bforge._active_set._multipliers_once_held``.

        Returns
        -------
        Callable[..., Any]
            The same with a note of `curvatures_of_a_hold` and of whether it found any.
        """

        def wrapper(expansion: Any, limit_sign: FloatArray, candidate: Any) -> Any:
            """Answer as the test does, and note the curvatures it decides by."""
            multipliers = find_multipliers(expansion, limit_sign, candidate)
            note: dict[str, Any] = {"is_minimum": multipliers is not None}
            # A note that cannot be made must not end a run of hours.
            try:
                note.update(curvatures_of_a_hold(expansion, limit_sign, candidate) or {})
            except (np.linalg.LinAlgError, ValueError, FloatingPointError) as error:
                note["error"] = repr(error)
            self.holds.append(note)
            return multipliers

        return wrapper


def optimize_and_record(iteration_limit: int, step_cap: int) -> None:
    """Make the call of ``optimize``, print what it returns and what its stages did.

    Parameters
    ----------
    iteration_limit : int
        The iteration limit of the call.
    step_cap : int
        The largest number of steps that the refinement is given. ``optimize`` gives
        it the iteration limit less the iterations of its first stage, and each step
        costs a set of second derivatives: the smaller of the two is passed on, so
        that the time of the run is bounded while the first stage has half of the
        iteration limit.
    """
    KEPT.mkdir(parents=True, exist_ok=True)
    recorder = _Recorder(KEPT / "run.jsonl", step_cap)
    write(
        f"{varied_count()} variables, iteration limit {iteration_limit}, at most {step_cap} steps "
        f"of the refinement; {json.dumps(memory())}"
    )
    kept = (optimization._run, optimization.refine, _active_set._expand, _active_set._try_move)
    kept_test = _active_set._multipliers_once_held
    _active_set._multipliers_once_held = recorder.hold(kept_test)
    optimization._run = recorder.first_stage(kept[0])
    optimization.refine = recorder.refinement(kept[1])
    _active_set._expand = recorder.expansion(kept[2])
    _active_set._try_move = recorder.trial(kept[3])
    began = time.perf_counter()
    try:
        result = run_optimize(iteration_limit)
    finally:
        optimization._run, optimization.refine = kept[0], kept[1]
        _active_set._expand, _active_set._try_move = kept[2], kept[3]
        _active_set._multipliers_once_held = kept_test
    seconds = time.perf_counter() - began
    values = result.values
    np.savez(
        KEPT / "coils.npz",
        coil_set_coefficients=np.asarray(values["coil_set_coefficients"]),
        coil_currents=np.asarray(values["coil_currents"]),
    )
    summary = {
        "kind": "result",
        "iteration_limit": iteration_limit,
        "step_cap": step_cap,
        "seconds": seconds,
        "converged": bool(result.converged),
        "message": result.message,
        "iterations": int(result.iteration_count),
        "multipliers": list(result.multipliers),
        "multiplier_ranges": [list(ends) for ends in result.multiplier_ranges],
        "values": {name: float(value) for name, value in values.items() if value.ndim == 0},
        "memory": memory(),
    }
    recorder.keep(summary)
    show_result(result, seconds, recorder.record)


def show_result(result: bforge.OptimizationResult, seconds: float, record: dict[str, Any]) -> None:
    """Print what ``optimize`` returned and what its two stages did.

    Parameters
    ----------
    result : bforge.OptimizationResult
        What ``optimize`` returned.
    seconds : float
        How long the call took, in s.
    record : dict[str, Any]
        The lines that the recorder kept of the first stage and of the refinement.
    """
    values = result.values
    write(
        f"optimize: {seconds:.1f} s, converged {result.converged} after "
        f"{result.iteration_count} iterations: {result.message}"
    )
    write(f"relative_squared_flux {float(values['relative_squared_flux'])!r} m^2")
    for constraint, multiplier, ends in zip(
        CONSTRAINTS, result.multipliers, result.multiplier_ranges, strict=True
    ):
        write(
            f"  {constraint.quantity} {constraint.relation} {constraint.bound!r}: "
            f"{float(values[constraint.quantity])!r}, multiplier {multiplier!r}, range "
            f"{ends[0]!r} to {ends[1]!r}"
        )
    write(f"currents {[float(current) for current in values['coil_currents']]} A")
    lengths = [
        float(bforge.curve_length(coil, COIL_POINT_COUNT))
        for coil in np.asarray(values["coil_set_coefficients"])
    ]
    write(f"lengths {lengths} m")
    limits = variables()
    for name, (lower, upper) in limits.items():
        entries = np.asarray(values[name])
        on_limit = (upper > lower) & ((entries <= lower) | (entries >= upper))
        write(f"entries of {name} on a limit: {int(np.sum(on_limit))}")
    first, refinement = record["first_stage"], record["refinement"]
    write(
        f"first stage: {first['iterations']} iterations in {first['seconds']:.1f} s, "
        f"{first['message']}; evaluations {json.dumps(first['evaluations'])}"
    )
    write(
        f"refinement: {refinement['steps']} of {refinement['step_limit']} steps in "
        f"{refinement['seconds']:.1f} s; evaluations {json.dumps(refinement['evaluations'])}"
    )
    refused = [
        note
        for note in refinement["tried_at_the_last_point"]
        if not note["taken"] and note.get("changes")
    ]
    if refused:
        changes = np.concatenate([note["changes"] for note in refused])
        by_the_model = np.concatenate([note["changes_by_the_whole_set"] for note in refused])
        write(
            f"{len(refused)} moves refused at the last point, with {changes.size} evaluations of "
            f"the minimized quantity: it rises at {int(np.sum(changes > 0.0))}; its change over "
            "that of the model with every bound kept, least, median and most: "
            f"{spread(list(changes / by_the_model))}"
        )
    for hold in refinement["holds"]:
        write(f"the point without the bounds that hold it weakly: {json.dumps(hold)}")
    write(
        f"largest footprint: {first['memory']['largest_footprint']:.2f} GB to the end of the "
        f"first stage, {refinement['memory']['largest_footprint']:.2f} GB to the end of the "
        f"refinement, {memory()['largest_footprint']:.2f} GB in all"
    )


def curve_and_derivative(
    coefficients: FloatArray, parameter: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Evaluate coils and their derivatives at given curve parameters.

    Parameters
    ----------
    coefficients : FloatArray
        The coefficients of the coils, in m, of shape ``(C, M, 3)``.
    parameter : FloatArray
        The curve parameters, in rad, of shape ``(C, P)``.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        The positions, in m, and their derivatives with respect to the parameter, in
        m/rad, each of shape ``(C, P, 3)``.
    """
    harmonic = harmonic_of_each_row()
    is_sine = np.arange(harmonic.size) % 2 == 1
    phase = parameter[:, :, None] * harmonic
    basis = np.where(is_sine, np.sin(phase), np.cos(phase))
    rate = harmonic * np.where(is_sine, np.cos(phase), -np.sin(phase))
    position = np.einsum("cpm,cmi->cpi", basis, coefficients)
    velocity = np.einsum("cpm,cmi->cpi", rate, coefficients)
    return position, velocity


def distance_between_coils(moved: FloatArray, kept: FloatArray) -> FloatArray:
    """Measure how far each of a set of coils is from the coil of the same place in another.

    Parameters
    ----------
    moved : FloatArray
        The coefficients of the coils to measure from, in m, of shape ``(C, M, 3)``.
    kept : FloatArray
        The coefficients of the coils to measure to, in m, of the same shape.

    Returns
    -------
    FloatArray
        For each coil, the largest distance from one of 1024 points of the first to the
        curve of the second, in m, of shape ``(C,)``, whatever the parameter of either
        is: the foot of each point is sought from the nearest of 1024 points of the
        second by Newton steps on the parameter.
    """
    grid = parameter_grid(moved.shape[0], 1024)
    points, _ = curve_and_derivative(moved, grid)
    targets, _ = curve_and_derivative(kept, grid)
    apart = np.linalg.norm(points[:, :, None, :] - targets[:, None, :, :], axis=-1)
    parameter = np.take_along_axis(grid, np.argmin(apart, axis=2), axis=1)
    step = 1.0e-6
    for _ in range(8):
        foot, velocity = curve_and_derivative(kept, parameter)
        _, ahead = curve_and_derivative(kept, parameter + step)
        _, behind = curve_and_derivative(kept, parameter - step)
        acceleration = (ahead - behind) / (2.0 * step)
        offset = foot - points
        slope = np.sum(offset * velocity, axis=-1)
        curvature = np.sum(velocity**2, axis=-1) + np.sum(offset * acceleration, axis=-1)
        parameter = parameter - slope / np.where(curvature > 0.0, curvature, np.inf)
    foot, _ = curve_and_derivative(kept, parameter)
    nearest = np.minimum(np.linalg.norm(foot - points, axis=-1), np.min(apart, axis=2))
    largest: FloatArray = np.max(nearest, axis=1)
    return largest


def describe_step(before: FloatArray, after: FloatArray) -> dict[str, float]:
    """Say how far a step of the refinement moves the variables and the coils.

    Parameters
    ----------
    before : FloatArray
        The scaled variables at the point that the step leaves.
    after : FloatArray
        The scaled variables at the point that it reaches.

    Returns
    -------
    dict[str, float]
        The largest change of a scaled variable, the largest displacement of one of
        the 160 points of a coil, in m, the share of the squared displacement of those
        points that is across the coil, the largest distance from the new coils to the
        old, in m, and the largest relative change of a current.
    """
    old, old_currents = coils_of(before)
    new, new_currents = coils_of(after)
    grid = parameter_grid(COIL_COUNT, COIL_POINT_COUNT)
    old_points, velocity = curve_and_derivative(old, grid)
    new_points, _ = curve_and_derivative(new, grid)
    displacement = new_points - old_points
    tangent = velocity / np.linalg.norm(velocity, axis=-1, keepdims=True)
    along = np.sum(displacement * tangent, axis=-1)
    total = max(float(np.sum(displacement**2)), 1.0e-300)
    return {
        "largest_change": float(np.max(np.abs(after - before))),
        "largest_displacement": float(np.max(np.linalg.norm(displacement, axis=-1))),
        "share_across": 1.0 - float(np.sum(along**2)) / total,
        "coil_moved": float(np.max(distance_between_coils(new, old))),
        "current_change": float(np.max(np.abs(new_currents / old_currents - 1.0))),
    }


def spread(values: list[float]) -> str:
    """Give the least, the median and the largest of some numbers as text.

    Parameters
    ----------
    values : list[float]
        The numbers, at least one.

    Returns
    -------
    str
        The three, each with three digits.
    """
    return f"{np.min(values):.2e}, {np.median(values):.2e}, {np.max(values):.2e}"


def show_steps() -> None:
    """Print what the kept lines of a run say of the steps of its refinement."""
    lines = [json.loads(line) for line in (KEPT / "run.jsonl").read_text().splitlines()]
    expansions = [line for line in lines if line["kind"] == "expansion"]
    write(f"{len(expansions)} points expanded, {len(expansions) - 1} steps between them")
    hessian = [
        line["objective_hessian_seconds"] + line["margins_hessian_seconds"] for line in expansions
    ]
    write(
        f"second derivatives at a point, least, median and most: {spread(hessian)} s; the first "
        f"{hessian[0]:.1f} s, with its compilation"
    )
    footprint = max(line["memory"]["largest_footprint"] for line in lines)
    write(f"largest footprint {footprint:.2f} GB")
    if len(expansions) < 2:
        return
    turns = np.diff([line["at"] for line in expansions])
    write(f"from one expansion to the next, least, median and most: {spread(list(turns))} s")
    steps = [
        describe_step(np.array(first["point"]), np.array(second["point"]))
        for first, second in itertools.pairwise(expansions)
    ]
    for name, unit in (
        ("largest_change", "of the distance between the limits"),
        ("largest_displacement", "m"),
        ("coil_moved", "m"),
        ("share_across", "of the squared displacement"),
        ("current_change", "of a current"),
    ):
        write(f"{name}, least, median and most: {spread([step[name] for step in steps])} {unit}")
    falls = [
        (first["value"] - second["value"]) / abs(first["value"])
        for first, second in itertools.pairwise(expansions)
    ]
    write(f"fall of the minimized quantity in a step, over itself: {spread(falls)}")
    write(
        "fall over all the steps, over itself: "
        f"{(expansions[0]['value'] - expansions[-1]['value']) / abs(expansions[0]['value']):.2e}"
    )
    tried = [len(line["tried_before"]) for line in expansions[1:]]
    write(
        "moves tried at a point, least, median and most: "
        f"{spread([float(count) for count in tried])}"
    )
    for quarter, part in enumerate(np.array_split(np.arange(len(steps)), 4)):
        if part.size:
            changes = [steps[index]["largest_change"] for index in part]
            write(
                f"quarter {quarter + 1}: median largest change {np.median(changes):.2e}, fall "
                f"{sum(falls[index] for index in part):.2e}"
            )
    # The step from a point is the last move that was taken there, in part or whole. A
    # step with no such move brought the point back to the constraints.
    moves: list[dict[str, Any]] = []
    for line in expansions[1:]:
        taken = [note for note in line["tried_before"] if note["taken"] and "error" not in note]
        if taken:
            moves.append(taken[-1])
    write(f"steps that are a move of the model: {len(moves)} of {len(steps)}")
    if not moves:
        return
    to_stationary = sum(note["is_to_stationary_point"] for note in moves)
    relative = [abs(note["curvature"]) / note["largest_curvature"] for note in moves]
    level = sum(ratio < 1.0e-6 for ratio in relative)
    write(
        f"of those, {to_stationary} are to the stationary point of the model and {level} are "
        "along a direction whose curvature in the model is below 1e-6 of its largest"
    )
    write(
        f"curvature along such a move over the largest, least, median and most: {spread(relative)}"
    )
    working_sets = {tuple(note["held_constraints"]) for note in moves}
    write(f"constraints in the working set of such a move: {sorted(working_sets)}")


def main(arguments: list[str]) -> None:
    """Run what the arguments ask for.

    Parameters
    ----------
    arguments : list[str]
        ``start``, ``cost``, ``optimize`` with an iteration limit and the largest number
        of steps of the refinement, ``steps``, or ``second_derivatives`` with or without
        a revision.
    """
    if arguments == ["start"]:
        show_start()
    elif arguments == ["cost"]:
        show_cost()
    elif arguments[:1] == ["optimize"] and len(arguments) == 3:
        optimize_and_record(int(arguments[1]), int(arguments[2]))
    elif arguments == ["steps"]:
        show_steps()
    elif arguments == ["second_derivatives"]:
        take_second_derivatives(None)
    elif arguments[:1] == ["second_derivatives"] and len(arguments) == 2:
        require_the_working_tree()
        take_second_derivatives(arguments[1])
        compare_second_derivatives(arguments[1])
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
