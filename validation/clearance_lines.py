"""Measurements of the clearance of winding packs, for section 12 of ``docs/validation.md``.

Run it with the project's interpreter, from the root of the repository::

    uv run python validation/clearance_lines.py cost
    uv run python validation/clearance_lines.py slope
    uv run python validation/clearance_lines.py pinned
    uv run python validation/clearance_lines.py plus
    uv run python validation/clearance_lines.py finer
    uv run python validation/clearance_lines.py corners

``cost`` prints the time and the memory of one compiled call of the clearance between
winding packs and of its gradient with respect to the coefficients of the coils. The
coils are circles of radius 1 m in planes through the z axis, with their centres evenly
spaced on a circle of radius 5.5 m, and winding packs of 0.18 m by 0.15 m. The clearance
is that of the first coils of the set to all of its coils, as ``stellarator_coils`` takes
it from the coils of half a field period, with a smoothing length of 1 mm. Each
measurement runs in a process of its own, because the peak memory of a process never
falls. The time is the shortest of five calls after the first. The memory is that of
the gradient: the growth of the peak resident memory of the process over its first call,
which also compiles it.
It runs on any revision whose ``bforge.clearance._first_coils_clearance`` takes the same
arguments, so that two revisions can be compared on one machine.

``slope`` moves one circular coil past another, in steps of 0.2 mm, and prints the
largest change of the derivative of the clearance between two steps while the winding
packs are apart. The first coil is a circle of radius 1 m about the origin in the plane
z = 0. The second is such a circle turned by 36.9 degrees about the y axis, with its
centre at (0.35, 2.6 - shift, 0.21) m, for a shift from 0 to 0.62 m. Both have 32
points, winding packs of 0.1 m by 0.2 m turned by 0.2 rad, and three places on a side.

``pinned`` prints ``coil_coil_distance`` and ``bend_radius`` of ``stellarator_coils``
with every bit, and a digest of their gradients in the coefficients of the coils, with
and without compilation, on the starting coils of section 19.2 and on those coils moved
by a random 2% of their harmonics. Two revisions give the same numbers in every bit if
they print the same lines. It also prints the two clearances of those coils, which a
change of the clearances does change.

``plus`` counts the positive clearances among twelve pairs of coaxial winding packs of
0.3 m by 0.1 m that overlap like a plus sign: the second is turned by a quarter turn to
the first, and its centre is up to 0.1 m from that of the first along the radius and
along the axis. They are the pairs of
``test_winding_packs_that_overlap_like_a_plus_sign_need_places_a_shorter_side_apart``.

``finer`` prints the gap between the winding packs of the eighteen coils of section
20.5, at the optimum of the plant around them, with 64, 128 and 256 points on a coil.

``corners`` prints, for two winding packs that twist on a circle, the largest and the
smallest gap from the corners of the winding pack itself to its pieces, with the bounds
of section 12.1. The corners are those of 64 cross-sections to each step of the pieces.
The first winding pack is that of section 12.3, of 0.2 m by 0.3 m on a circle of radius
2 m with 64 points, turned by ``0.5 sin(4 phi)`` rad. The second is of 0.6 m by 0.1 m on
a circle of radius 5 m with 256 points, turned by ``0.3 sin(15 phi)`` rad.
"""

import hashlib
import importlib.util
import resource
import subprocess
import sys
import time
from functools import partial
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np

import bforge
from bforge.clearance import _first_coils_clearance

MAJOR_RADIUS = 5.5
COIL_RADIUS = 1.0
WINDING_PACK_WIDTH = 0.18
WINDING_PACK_RATIO = 1.2
SMOOTHING_LENGTH = 1.0e-3
# Number of coils, of first coils, of points on a coil and of places on a side.
COST_CASES = [(50, 5, 128, 3), (50, 5, 64, 3), (12, 12, 64, 3), (12, 12, 64, 5)]
REPEAT_COUNT = 5
GIGABYTE = 1.0e9
SHIFT_COUNT = 3101
LARGEST_SHIFT = 0.62
STAGE_TWO_CASE = Path(__file__).resolve().parent / "stage_two_optimization.py"
FIDELITY_TESTS = Path(__file__).resolve().parents[1] / "tests" / "test_fidelity.py"
PINNED_QUANTITIES = ("coil_coil_distance", "bend_radius")
# Radius of the circle in m, harmonic and amplitude in rad of the rotation, the two sides
# of the winding pack in m, and the number of points on the coil.
CORNER_CASES = [(2.0, 4, 0.5, 0.2, 0.3, 64), (5.0, 15, 0.3, 0.6, 0.1, 256)]
CROSS_SECTIONS_TO_A_STEP = 64


def ring_of_circles(coil_count: int) -> np.ndarray:
    """Return the Fourier coefficients of circular coils around the z axis.

    Parameters
    ----------
    coil_count : int
        Number of coils.

    Returns
    -------
    np.ndarray
        The coefficients, in m, of shape ``(coil_count, 3, 3)``, in the order of
        ``curve_position``: circles of radius ``COIL_RADIUS`` in planes through the z
        axis, with their centres evenly spaced on a circle of radius ``MAJOR_RADIUS``.
    """
    angle = 2.0 * np.pi * np.arange(coil_count) / coil_count
    outward = np.stack([np.cos(angle), np.sin(angle), np.zeros(coil_count)], axis=1)
    upward = np.tile([0.0, 0.0, COIL_RADIUS], (coil_count, 1))
    return np.stack([MAJOR_RADIUS * outward, COIL_RADIUS * outward, upward], axis=1)


def resident_memory() -> float:
    """Return the resident memory of this process.

    Returns
    -------
    float
        The memory, in bytes.
    """
    pages = int(Path("/proc/self/statm").read_text(encoding="utf-8").split()[1])
    return float(pages * resource.getpagesize())


def measure(coil_count: int, first_coil_count: int, point_count: int, side_point_count: int) -> str:
    """Time one compiled call and one compiled gradient of the clearance in this process.

    Parameters
    ----------
    coil_count : int
        Number of coils of the set.
    first_coil_count : int
        Number of coils, the first of the set, from which the gaps are taken.
    point_count : int
        Number of points on each coil.
    side_point_count : int
        Number of places on each side of a cross-section.

    Returns
    -------
    str
        One line with the time of a call and of a gradient, in ms, and the memory that
        the first gradient took, in GB.
    """
    coefficients = jnp.asarray(ring_of_circles(coil_count))
    winding_pack = (
        jnp.asarray(WINDING_PACK_WIDTH),
        jnp.asarray(WINDING_PACK_RATIO),
        jnp.zeros((coil_count, point_count)),
    )

    def clearance(coil_set_coefficients: jax.Array) -> jax.Array:
        return _first_coils_clearance(
            coil_set_coefficients,
            point_count,
            winding_pack,
            side_point_count,
            SMOOTHING_LENGTH,
            first_coil_count,
        )

    times = []
    for function in (jax.jit(clearance), jax.jit(jax.grad(clearance))):
        before = resident_memory()
        jax.block_until_ready(function(coefficients))
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * 1024.0
        memory = (peak - before) / GIGABYTE
        repeats = []
        for _ in range(REPEAT_COUNT):
            start = time.perf_counter()
            jax.block_until_ready(function(coefficients))
            repeats.append(time.perf_counter() - start)
        times.append(1.0e3 * min(repeats))
    return (
        f"{coil_count} coils, the first {first_coil_count}, {point_count} points, "
        f"{side_point_count} places on a side: a call {times[0]:.0f} ms, "
        f"a gradient {times[1]:.0f} ms and {memory:.2f} GB\n"
    )


def passing_clearance(shift: jax.Array, smoothing_length: float) -> jax.Array:
    """Return the clearance of two circular coils, one moved past the other.

    Parameters
    ----------
    shift : jax.Array
        Distance by which the second coil is moved towards the first, in m, a scalar.
    smoothing_length : float
        Length of the smooth minimum, in m.

    Returns
    -------
    jax.Array
        The clearance between the winding packs, in m, a scalar.
    """
    first = jnp.asarray([[0.0, 0.0, 0.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
    turn = jnp.asarray([[0.8, 0.0, 0.6], [0.0, 1.0, 0.0], [-0.6, 0.0, 0.8]])
    second = (first @ turn.T).at[0].set(jnp.stack([0.35, 2.6 - shift, 0.21]))
    return bforge.winding_pack_set_coil_clearance(
        jnp.stack([first, second]), 32, 0.1, 0.5, 0.2, 3, smoothing_length
    )


def largest_change_of_slope(smoothing_length: float) -> str:
    """Scan the clearance of the passing coils and find where its derivative changes most.

    Parameters
    ----------
    smoothing_length : float
        Length of the smooth minimum, in m.

    Returns
    -------
    str
        One line with the largest and the median change of the derivative of the
        clearance in the shift, dimensionless, between two steps of the scan at which
        the clearance is positive, and the clearance at the largest, in m.
    """
    value_and_slope = jax.jit(
        jax.value_and_grad(lambda shift: passing_clearance(shift, smoothing_length))
    )
    shifts = np.linspace(0.0, LARGEST_SHIFT, SHIFT_COUNT)
    results = np.array([value_and_slope(jnp.asarray(shift)) for shift in shifts])
    apart = results[:-1, 0] > 0.0
    change = np.abs(np.diff(results[:, 1]))[apart]
    largest = int(np.argmax(change))
    clearance = results[:-1, 0][apart][largest]
    return (
        f"smoothing length {smoothing_length:g} m: the slope changes by {change[largest]:.4f} "
        f"at the most between two steps, at a clearance of {clearance:.4f} m, "
        f"and by {np.median(change):.1e} at the median\n"
    )


def module_of(path: Path) -> ModuleType:
    """Import a file of the repository that is in no package.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    ModuleType
        The module: ``validation/stage_two_optimization.py`` holds the case of section
        19.2, and ``tests/test_fidelity.py`` the plant and the coils of section 20.3.
    """
    specification = importlib.util.spec_from_file_location(path.stem, path)
    if specification is None or specification.loader is None:
        raise RuntimeError(f"{path} cannot be imported")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def digest(gradient: jax.Array) -> str:
    """Return a digest of every bit of an array.

    Parameters
    ----------
    gradient : jax.Array
        The array, of any shape and in any units.

    Returns
    -------
    str
        The first 16 hexadecimal digits of the SHA-256 digest of its bytes.
    """
    return hashlib.sha256(np.asarray(gradient).tobytes()).hexdigest()[:16]


def print_pinned() -> None:
    """Print the distance between the coils of section 19.2 and their bend radius, bit for bit."""
    case = module_of(STAGE_TWO_CASE)
    assembly = case.coils_assembly()
    start = np.asarray(case.starting_coils())
    harmonic = 1.0 + np.arange(start.shape[1])[None, :, None]
    moved = start + 0.02 * np.random.default_rng(0).standard_normal(start.shape) / harmonic
    inputs = {**case.FIXED_INPUTS, "coil_currents": np.full(start.shape[0], case.COIL_CURRENT)}

    def quantity(coil_set_coefficients: jax.Array, name: str) -> jax.Array:
        return assembly.evaluate({**inputs, "coil_set_coefficients": coil_set_coefficients})[name]

    for label, coefficients in (("starting coils", start), ("moved coils", moved)):
        values = assembly.evaluate({**inputs, "coil_set_coefficients": coefficients})
        sys.stdout.write(
            f"{label}: coil_coil_clearance {float(values['coil_coil_clearance']):.7f} m, "
            f"coil_plasma_clearance {float(values['coil_plasma_clearance']):.7f} m\n"
        )
        coils = jnp.asarray(coefficients)
        for name in PINNED_QUANTITIES:
            pinned = partial(quantity, name=name)
            sys.stdout.write(
                f"{label}, {name}: {float(pinned(coils)).hex()}, compiled "
                f"{float(jax.jit(pinned)(coils)).hex()}, gradient "
                f"{digest(jax.grad(pinned)(coils))}, compiled "
                f"{digest(jax.jit(jax.grad(pinned))(coils))}\n"
            )


def print_plus_signs() -> None:
    """Print how many winding packs that overlap like a plus sign have a positive clearance."""
    quarter_turn = np.stack([np.zeros(32), np.full(32, 0.5 * np.pi)])
    offsets = np.random.default_rng(0).uniform(-0.1, 0.1, (12, 2))
    for side_point_count in (3, 4, 5):
        clearances = []
        for radial_offset, axial_offset in offsets:
            radius = 2.0 + radial_offset
            coil_set = [
                [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0]],
                [[0.0, 0.0, axial_offset], [0.0, radius, 0.0], [radius, 0.0, 0.0]],
            ]
            clearances.append(
                float(
                    bforge.winding_pack_set_coil_clearance(
                        coil_set, 32, 0.3, 3.0, quarter_turn, side_point_count, 1.0e-6
                    )
                )
            )
        sys.stdout.write(
            f"{side_point_count} places on a side: {sum(gap > 0.0 for gap in clearances)} of "
            f"{len(clearances)} positive, the largest {max(clearances):.4f} m\n"
        )


def print_finer_grids() -> None:
    """Print the gap between the winding packs of the eighteen coils with more points."""
    tests = module_of(FIDELITY_TESTS)
    result = tests.best_plant(
        tests.coils_about(tests.BOUNDARY),
        tests.COIL_VALUES,
        tests.PLANT_DESIGN,
        tests.PLANT_LIMITS,
        tests.PLANT_CONSTRAINTS,
    )
    found = result.values
    size_ratio = float(found["major_radius"] / found["reference_major_radius"])
    pack = {
        "winding_pack_width": found["reference_winding_pack_width"],
        "winding_pack_ratio": found["reference_winding_pack_ratio"],
    }
    for point_count in (64, 128, 256):
        coils = bforge.stellarator_coils(
            tests.FIELD_PERIODS, point_count, 5, tests.BOUNDARY, 24, 12
        )
        gap = float(coils.evaluate({**tests.COIL_VALUES, **pack})["coil_coil_clearance"])
        sys.stdout.write(
            f"{point_count} points on a coil: a gap of {gap * size_ratio:.4f} m between "
            f"winding packs {float(found['winding_pack_width']):.4f} m wide\n"
        )


def corner_gaps(
    radius: float, harmonic: int, amplitude: float, width: float, height: float, point_count: int
) -> np.ndarray:
    """Return the gaps from the corners of a twisting winding pack to its pieces.

    Parameters
    ----------
    radius : float
        Radius of the circular coil, in m.
    harmonic : int
        Number of periods of the rotation around the coil.
    amplitude : float
        Largest rotation of the winding pack, in rad.
    width : float
        Side of the winding pack along its normal, in m.
    height : float
        Side of the winding pack along its binormal, in m.
    point_count : int
        Number of points on the coil, each the centre of one piece.

    Returns
    -------
    np.ndarray
        The gap from each corner of ``CROSS_SECTIONS_TO_A_STEP`` cross-sections of the
        winding pack to each step of the pieces, in m. A corner is on the winding pack,
        so the gap is what the pieces add to it or take from it.
    """
    coil = np.array([[0.0, 0.0, 0.0], [0.0, radius, 0.0], [radius, 0.0, 0.0]])
    fine_count = CROSS_SECTIONS_TO_A_STEP * point_count
    fine_rotation = amplitude * np.sin(harmonic * 2.0 * np.pi * np.arange(fine_count) / fine_count)
    centre = np.asarray(bforge.curve_position(coil, fine_count))
    normal = np.asarray(bforge.winding_pack_normal(coil, fine_count, fine_rotation))
    binormal = np.asarray(bforge.winding_pack_binormal(coil, fine_count, fine_rotation))
    corners = np.concatenate(
        [
            centre + 0.5 * side * width * normal + 0.5 * face * height * binormal
            for side in (1.0, -1.0)
            for face in (1.0, -1.0)
        ]
    )
    rotation = amplitude * np.sin(harmonic * 2.0 * np.pi * np.arange(point_count) / point_count)
    gap = jax.jit(
        jax.vmap(
            lambda corner: bforge.winding_pack_set_plasma_clearance(
                coil[None, :, :],
                point_count,
                width,
                width / height,
                rotation[None, :],
                corner[None, :],
                1.0e-9,
            )
        )
    )
    return np.concatenate(
        [np.asarray(gap(jnp.asarray(part))) for part in np.array_split(corners, 32)]
    )


def print_corners() -> None:
    """Print how far the corners of twisting winding packs are from their pieces."""
    for radius, harmonic, amplitude, width, height, point_count in CORNER_CASES:
        gaps = corner_gaps(radius, harmonic, amplitude, width, height, point_count)
        spacing = 2.0 * np.pi * radius / point_count
        sagitta = spacing**2 / (8.0 * radius)
        twist = amplitude * harmonic / radius * spacing / 4.0
        half_diagonal = 0.5 * np.hypot(width, height)
        longer, shorter = max(width, height), min(width, height)
        sys.stdout.write(
            f"radius {radius} m, {width} m by {height} m, {point_count} points: the gap of a "
            f"corner is {np.max(gaps):.3e} m at the most and {np.min(gaps):.3e} m at the "
            f"least. Too large by {sagitta + twist * longer:.3e} m at the most with the "
            f"longer side, {sagitta + twist * shorter:.3e} m with the shorter, and too small "
            f"by {sagitta * (1.0 + half_diagonal / radius) ** 2 + twist * longer:.3e} m\n"
        )


def print_costs() -> None:
    """Print the cost of every case, each measured in a process of its own."""
    for case in COST_CASES:
        command = [sys.executable, __file__, "one", *(str(count) for count in case)]
        subprocess.run(command, check=True)


def print_slopes() -> None:
    """Print the largest change of slope with a smoothing length of 1 cm and of 1 mm."""
    for smoothing_length in (1.0e-2, 1.0e-3):
        sys.stdout.write(largest_change_of_slope(smoothing_length))


MODES = {
    "cost": print_costs,
    "slope": print_slopes,
    "pinned": print_pinned,
    "plus": print_plus_signs,
    "finer": print_finer_grids,
    "corners": print_corners,
}


def main() -> None:
    """Print the measurements of the mode given on the command line.

    ``cost`` runs the script again for each of its cases, with ``one`` and the four
    counts of the case, which prints that case alone.
    """
    arguments = sys.argv[1:]
    if len(arguments) == 5 and arguments[0] == "one":
        sys.stdout.write(measure(*(int(count) for count in arguments[1:])))
    elif len(arguments) == 1 and arguments[0] in MODES:
        MODES[arguments[0]]()
    else:
        raise SystemExit(f"give one of: {', '.join(MODES)}")


if __name__ == "__main__":
    main()
