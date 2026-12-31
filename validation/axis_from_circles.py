r"""Go from circles to coils with a magnetic axis and a given field strength, by ``optimize``.

Section 20.7 of ``docs/validation.md`` has the case. Run it from the root of the
repository::

    uv run python -W ignore validation/axis_from_circles.py

Circles in planes through the ``z`` axis with their centres at the height zero have no magnetic
axis, so that their field strength is ``nan`` and no search can start from them with a constraint
on it, which the script shows. Then it minimizes the relative squared flux through the boundary
of the published stage-two case alone, for ten iterations, and once more with the field strength
held at 1.1 times what the coils have by then. It prints what each call returned, with the
residue and the rotational transform on the axis, and the distance between the coils, which
every call bounds. It takes about two minutes.

The boundary and the circles are those of ``validation/stage_two_optimization.py``, which this
script loads by its path. It is no test: it imports ``bforge``.
"""

import importlib.util
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from types import ModuleType

import numpy as np
from numpy.typing import NDArray

import bforge

FloatArray = NDArray[np.float64]

REPOSITORY = Path(__file__).resolve().parent.parent
FIELD_PERIOD_COUNT = 2
POINT_COUNT = 64
SIDE_POINT_COUNT = 3
ANGLE_POINT_COUNT = 16
CURVE_ORDER = 2
# A coefficient of the harmonic n may leave its start by this over n, in m.
COEFFICIENT_HALF_SPAN = 0.3
# The limits of the currents while the first is held, and while all are free, in A.
CURRENT_LIMITS = (0.5e5, 1.5e5)
FREE_CURRENT_LIMITS = (0.5e5, 2.0e5)
FLUX_ITERATIONS = 10
ITERATION_LIMIT = 200
# The field strength asked for, over that of the coils that the flux alone leads to.
STRENGTH_RATIO = 1.1
SHAPE_CONSTRAINTS = (
    bforge.at_most("coil_set_length", 18.0),
    bforge.at_least("bend_radius", 0.1),
    bforge.at_least("coil_coil_distance", 0.08),
    bforge.at_most("speed_variance", 0.01),
)
# The inputs that no variable replaces. Only the smoothing length enters the search.
FIXED_INPUTS = {
    "winding_pack_width": 0.05,
    "winding_pack_ratio": 1.0,
    "winding_pack_rotation": 0.0,
    "tape_width": 0.004,
    "smoothing_length": 1.0e-3,
    "smoothing_force_per_length": 1.0,
    "smoothing_field_strength": 1.0e-3,
    "smoothing_strain": 1.0e-5,
}


def write(line: str) -> None:
    """Write one line to the standard output at once.

    Parameters
    ----------
    line : str
        The line, without its end.
    """
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def load_case() -> ModuleType:
    """Import ``validation/stage_two_optimization.py``, which has the boundary and the circles.

    Returns
    -------
    ModuleType
        The module.
    """
    specification = importlib.util.spec_from_file_location(
        "stage_two_optimization", REPOSITORY / "validation" / "stage_two_optimization.py"
    )
    if specification is None or specification.loader is None:
        raise ImportError("validation/stage_two_optimization.py cannot be loaded")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def transform_on_the_axis(residue: float) -> float:
    """Give the rotational transform on an axis from its residue.

    Parameters
    ----------
    residue : float
        The residue, dimensionless.

    Returns
    -------
    float
        ``Np / pi`` times the arc sine of its square root, which is the transform up to half the
        number of field periods, and ``nan`` for a residue that is not between 0 and 1.
    """
    if not 0.0 < residue < 1.0:
        return float("nan")
    return float(FIELD_PERIOD_COUNT / np.pi * np.arcsin(np.sqrt(residue)))


def search(
    coils: bforge.Assembly,
    circles: FloatArray,
    start: dict[str, FloatArray],
    current_limits: tuple[FloatArray, FloatArray],
    constraints: Sequence[bforge.Constraint],
    iteration_limit: int,
) -> bforge.OptimizationResult:
    """Minimize the relative squared flux and print what came of it.

    Parameters
    ----------
    coils : bforge.Assembly
        The coils of the case.
    circles : FloatArray
        The coefficients of the circles, in m, about which the limits are.
    start : dict[str, FloatArray]
        The coils to start from: their coefficients in m and their currents in A.
    current_limits : tuple[FloatArray, FloatArray]
        The limits of the currents, in A.
    constraints : Sequence[bforge.Constraint]
        The constraints beside those on the shape of the coils.
    iteration_limit : int
        Largest number of iterations.

    Returns
    -------
    bforge.OptimizationResult
        What `optimize` returned.
    """
    harmonic = np.maximum((np.arange(circles.shape[1]) + 1) // 2, 1)
    reach = COEFFICIENT_HALF_SPAN / harmonic[:, None]
    began = time.perf_counter()
    result = bforge.optimize(
        coils,
        "relative_squared_flux",
        {
            "coil_set_coefficients": (circles - reach, circles + reach),
            "coil_currents": current_limits,
        },
        fixed=FIXED_INPUTS,
        constraints=[*SHAPE_CONSTRAINTS, *constraints],
        start=start,
        iteration_limit=iteration_limit,
    )
    seconds = time.perf_counter() - began
    names = ("relative_squared_flux", "closed_line_residue", "magnetic_field_strength")
    flux, residue, strength = (float(result.values[name]) for name in names)
    transform = transform_on_the_axis(residue)
    write(
        f"  converged {result.converged} after {result.iteration_count} iterations and "
        f"{seconds:.0f} s: {result.message}"
    )
    write(
        f"  relative squared flux {flux:.4g} m^2, residue {residue:.4f}, transform on the axis "
        f"{transform:.4f}, field strength {strength:.6g} T"
    )
    write(f"  coil_coil_distance {float(result.values['coil_coil_distance']):.6f} m")
    return result


def main() -> None:
    """Make the searches of section 20.7 and print them."""
    case = load_case()
    coils = bforge.stellarator_coils(
        FIELD_PERIOD_COUNT,
        POINT_COUNT,
        SIDE_POINT_COUNT,
        case.boundary_coefficients(),
        ANGLE_POINT_COUNT,
        ANGLE_POINT_COUNT,
    )
    circles = case.starting_coils()[:, : 2 * CURVE_ORDER + 1]
    count = circles.shape[0]
    at_the_circles = {
        "coil_set_coefficients": circles,
        "coil_currents": np.full(count, case.COIL_CURRENT),
    }
    lower, upper = (np.full(count, limit) for limit in CURRENT_LIMITS)
    # The relative flux does not depend on the size of the currents, so one of them is held.
    lower[0] = upper[0] = case.COIL_CURRENT

    write("from the circles, with a field strength of 0.25 T asked for at once:")
    asked = bforge.equal_to("magnetic_field_strength", 0.25)
    result = search(coils, circles, at_the_circles, (lower, upper), [asked], FLUX_ITERATIONS)
    moved = np.max(np.abs(result.values["coil_set_coefficients"] - circles))
    write(f"  it moved no coefficient by more than {moved:.1e} m")
    write(f"from the circles, the flux alone, at most {FLUX_ITERATIONS} iterations:")
    first = search(coils, circles, at_the_circles, (lower, upper), [], FLUX_ITERATIONS)
    wanted = STRENGTH_RATIO * float(first.values["magnetic_field_strength"])
    write(f"from there, with the field strength held at {wanted:.6g} T:")
    start = {
        "coil_set_coefficients": np.asarray(first.values["coil_set_coefficients"]),
        "coil_currents": STRENGTH_RATIO * np.asarray(first.values["coil_currents"]),
    }
    free = tuple(np.full(count, limit) for limit in FREE_CURRENT_LIMITS)
    held = bforge.equal_to("magnetic_field_strength", wanted)
    search(coils, circles, start, free, [held], ITERATION_LIMIT)


if __name__ == "__main__":
    main()
