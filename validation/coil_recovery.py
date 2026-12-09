r"""Run the recovery of circular coils of section 16.2 of ``docs/validation.md`` by itself.

The tests assert that recovery at its tolerances. This script runs the same case, which
it takes from ``tests/test_coils.py``, and prints what that section reports and no test
asserts: the time of a run, the results from starts beside the one that the section
fixes, the results with the variance of the speed bounded, and the curvatures of the
squared flux at the loops. Run it from the root of the repository::

    uv run python -W ignore validation/coil_recovery.py recover 1
    uv run python -W ignore validation/coil_recovery.py recover 2
    uv run python -W ignore validation/coil_recovery.py recover 2 1e-6
    uv run python -W ignore validation/coil_recovery.py starts 2
    uv run python -W ignore validation/coil_recovery.py curvatures

``recover`` takes the order of the coil and, if a third argument is given, bounds
``speed_variance`` by it. ``starts`` takes the order and runs six other starts in turn:
three whose rows differ from those of the section by up to 8 roundings, and three by up
to 1%. At the order 1 the rows that differ are the constant and the sine row, and at the
order 2 the two rows of the second harmonic. ``curvatures`` prints, for each order, the
eigenvalues of the second derivatives of the squared flux at the loops over the largest
of them, with each variable counted over the distance between its limits.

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
    fixed = {
        name: value
        for name, value in case.LOOP_INPUTS.items()
        if name not in {"coil_set_coefficients", "coil_currents"}
    }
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
                **fixed,
                "coil_set_coefficients": coefficients.reshape(1, row_count, 3),
                "coil_currents": jnp.stack([current]),
            }
            squared_flux: jax.Array = assembly.evaluate(inputs)["squared_flux"]
            return squared_flux

        hessian = np.asarray(jax.hessian(flux)(jnp.zeros(places.size + 1)))
        eigenvalues = np.linalg.eigvalsh(hessian)
        ratios = ", ".join(f"{ratio:.2e}" for ratio in eigenvalues / eigenvalues[-1])
        write(f"order {curve_order}, {places.size + 1} variables: {ratios}")


def main(arguments: list[str]) -> None:
    """Run what the arguments ask for.

    Parameters
    ----------
    arguments : list[str]
        ``recover`` with an order and, optionally, a limit of the variance of the speed,
        ``starts`` with an order, or ``curvatures``.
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
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
