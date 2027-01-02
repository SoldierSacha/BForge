"""Measurements of the clearance of winding packs, for section 12 of ``docs/validation.md``.

Run it with the project's interpreter, from the root of the repository::

    uv run python validation/clearance_lines.py cost
    uv run python validation/clearance_lines.py slope
    uv run python validation/clearance_lines.py pinned
    uv run python validation/clearance_lines.py plus
    uv run python validation/clearance_lines.py finer
    uv run python validation/clearance_lines.py corners
    uv run python validation/clearance_lines.py beside
    uv run python validation/clearance_lines.py swept
    uv run python validation/clearance_lines.py search
    uv run python validation/clearance_lines.py in_plane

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
of section 12.1, and the largest gap with twice the points. The corners are those of 64
cross-sections to each step of the pieces. The first winding pack is that of section
12.3, of 0.2 m by 0.3 m on a circle of radius 2 m with 64 points, turned by
``0.5 sin(4 phi)`` rad. The second is of 0.6 m by 0.1 m on a circle of radius 5 m with
256 points, turned by ``0.3 sin(15 phi)`` rad.

``beside`` prints, for the same two winding packs, how much larger the gap to the pieces
is than the distance to the winding pack itself, for points on circles about the centre
line at 0.1 m, 0.4 m and 1 m beyond the corners, with the factor of section 12.1. The
winding pack itself is sampled on 8192 cross-sections with 81 places on a side.

``swept`` reads ``output/simsopt_swept_packs.json``, which
``validation/simsopt_swept_packs.py`` writes, and prints the clearance between the
winding packs of each pair of neighbouring coils of NCSX, HSX and W7-X with 128 and with
256 points, beside the distance between the swept winding packs and the bounds of
section 12.8.

``search`` prints how far the place that the search of a line finds in the pieces of a
twisting winding pack is above the lowest place of the line. The winding pack is the
first of ``corners``, with 64, 128 and 256 points. 4000 straight lines pass a corner of
it within 0.03 m, inside or outside, in random directions, half a spacing of the points
to one and a half long. The lowest place of a line is taken over 4001 places of it and
4001 more about the lowest of those. It prints the same for a search that takes the
line as it lies in the frame of the piece in the middle of its part, without the motion
of that frame along the line, which the functions do not use.

``in_plane`` counts the gaps at which the clearance of two winding packs without sides
leaves its closed form, by the rotation of the winding pack, which a pack without sides
does not have. Two circles with 64 points each pass each other at a right angle, each
turned by half a step, at 64 gaps from 0.05 m to 0.71 m, with two places on a side and a
smoothing length of 1e-9 m times the scale of the set. The chord of each circle between
the two points beside its nearest place lies in the plane in which two pieces of the
other circle end. With ``x = pi / 64`` the chord of the circle of radius ``R`` is
``g + R (1 - cos(x)) - R' (1 / cos(x) - 1)`` from the place where the pieces of the
circle of radius ``R'`` end, and the clearance is the smaller of the two less
``l ln(8 n)``, with ``n`` the number of chords that have it. The circles have radii of
2 m and 2 m and of 3 m and 2 m, and the set is taken as it is, moved, turned by the
rotation of ``tests/test_clearance.py`` and scaled, the smoothing length with it. It
runs on any revision, so that two revisions can be compared.
"""

import hashlib
import importlib.util
import json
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
from scipy.spatial import cKDTree

import bforge
from bforge import clearance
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
BESIDE_DISTANCES = (0.1, 0.4, 1.0)
SWEPT_PACKS = Path(__file__).resolve().parents[1] / "output" / "simsopt_swept_packs.json"
SWEPT_POINT_COUNTS = (128, 256)
SEARCH_POINT_COUNTS = (64, 128, 256)
SEARCH_LINE_COUNT = 4000
SEARCH_PLACE_COUNT = 4001
SWEPT_SIDE_POINT_COUNT = 5
BOUND_GRID = 4096
IN_PLANE_POINT_COUNT = 64
IN_PLANE_SIDE_POINT_COUNT = 2
IN_PLANE_LENGTH = 1.0e-9
IN_PLANE_GAPS = [0.05 + 0.01 * index for index in range(60)] + [
    0.123456,
    0.2718281828,
    0.31415926,
    0.7071,
]
IN_PLANE_RADII = ((2.0, 2.0), (3.0, 2.0))
IN_PLANE_ROTATIONS = (0.0, 0.3, 1.1, -0.7)
# A proper rotation: 0.7 rad about z, then 1.1 rad about x, as in tests/test_clearance.py.
IN_PLANE_TURN = np.array(
    [[1.0, 0.0, 0.0], [0.0, np.cos(1.1), -np.sin(1.1)], [0.0, np.sin(1.1), np.cos(1.1)]]
) @ np.array([[np.cos(0.7), -np.sin(0.7), 0.0], [np.sin(0.7), np.cos(0.7), 0.0], [0.0, 0.0, 1.0]])
# What is done to the set: its scale, whether it is turned, and by what it is moved, in m.
IN_PLANE_MOVES = {
    "as it is": (1.0, False, (0.0, 0.0, 0.0)),
    "moved by (0.4, -1.3, 2.2) m": (1.0, False, (0.4, -1.3, 2.2)),
    "turned": (1.0, True, (0.0, 0.0, 0.0)),
    "turned and moved by (0.4, -1.3, 2.2) m": (1.0, True, (0.4, -1.3, 2.2)),
    "moved by (30, -20, 10) m": (1.0, False, (30.0, -20.0, 10.0)),
    "turned and moved by (30, -20, 10) m": (1.0, True, (30.0, -20.0, 10.0)),
    "moved by (1000, 0, 0) m": (1.0, False, (1000.0, 0.0, 0.0)),
    "a thousandth of the size": (1.0e-3, False, (0.0, 0.0, 0.0)),
    "a thousand times the size": (1.0e3, False, (0.0, 0.0, 0.0)),
}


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


def gaps_to_the_pieces(
    coil: np.ndarray,
    point_count: int,
    sides: tuple[float, float],
    rotation: np.ndarray,
    points: np.ndarray,
) -> np.ndarray:
    """Return the gap from each point to the pieces of one winding pack.

    Parameters
    ----------
    coil : np.ndarray
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``.
    point_count : int
        Number of points on the coil, each the centre of one piece.
    sides : tuple[float, float]
        Side of the winding pack along its normal and along its binormal, in m.
    rotation : np.ndarray
        Rotation of the winding pack at each point of the coil, in rad.
    points : np.ndarray
        The points, in m, of shape ``(n, 3)``.

    Returns
    -------
    np.ndarray
        The gap from each point to the pieces, in m, of shape ``(n,)``: the clearance
        of the point as a plasma of one point, with a smoothing length of 1e-9 m.
    """
    width, height = sides
    gap = jax.jit(
        jax.vmap(
            lambda point: bforge.winding_pack_set_plasma_clearance(
                coil[None, :, :],
                point_count,
                width,
                width / height,
                rotation[None, :],
                point[None, :],
                1.0e-9,
            )
        )
    )
    return np.concatenate(
        [np.asarray(gap(jnp.asarray(part))) for part in np.array_split(points, 32)]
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
    return gaps_to_the_pieces(coil, point_count, (width, height), rotation, corners)


def circle_bounds(
    radius: float, harmonic: int, amplitude: float, sides: tuple[float, float], point_count: int
) -> tuple[float, float, float]:
    """Return the bounds of section 12.1 for a winding pack that twists on a circle.

    Parameters
    ----------
    radius : float
        Radius of the circular coil, in m.
    harmonic : int
        Number of periods of the rotation around the coil.
    amplitude : float
        Largest rotation of the winding pack, in rad.
    sides : tuple[float, float]
        The two sides of the winding pack, in m.
    point_count : int
        Number of points on the coil.

    Returns
    -------
    tuple[float, float, float]
        The distance by which a gap is too large at the most and the distance by which
        it is too small at the most, in m, and the factor by which a gap beside the
        winding pack is too large at the most, dimensionless.
    """
    half_diagonal = 0.5 * float(np.hypot(*sides))
    half_step = np.pi / point_count
    twist = amplitude * harmonic**2 * (2.0 * half_step) ** 2 / 16.0 * max(sides)
    inside = (2.0 * half_step * radius) ** 2 / (8.0 * radius)
    outside = (radius + half_diagonal) * (1.0 / np.cos(half_step) - 1.0)
    rate = amplitude * harmonic / radius
    beside = float(np.hypot(1.0, rate * half_diagonal / (1.0 - half_diagonal / radius)))
    return inside + twist, outside + twist, beside


def print_corners() -> None:
    """Print how far the corners of twisting winding packs are from their pieces."""
    for radius, harmonic, amplitude, width, height, point_count in CORNER_CASES:
        gaps = corner_gaps(radius, harmonic, amplitude, width, height, point_count)
        finer = corner_gaps(radius, harmonic, amplitude, width, height, 2 * point_count)
        too_large, too_small, _ = circle_bounds(
            radius, harmonic, amplitude, (width, height), point_count
        )
        first_order = (
            amplitude * harmonic / radius * (2.0 * np.pi * radius / point_count) / 4.0
        ) * max(width, height)
        sys.stdout.write(
            f"radius {radius} m, {width} m by {height} m, {point_count} points: the gap of a "
            f"corner is {np.max(gaps):.3e} m at the most and {np.min(gaps):.3e} m at the "
            f"least. Too large by {too_large:.3e} m at the most and too small by "
            f"{too_small:.3e} m. With {2 * point_count} points it is {np.max(finer):.3e} m at "
            f"the most, {np.max(gaps) / np.max(finer):.2f} times nearer. |omega| ds / 4 times "
            f"the longer side is {first_order:.3e} m\n"
        )


def print_beside() -> None:
    """Print how much too large a gap beside a twisting winding pack is."""
    around = 2.0 * np.pi * np.arange(12) / 12
    for radius, harmonic, amplitude, width, height, point_count in CORNER_CASES:
        coil = np.array([[0.0, 0.0, 0.0], [0.0, radius, 0.0], [radius, 0.0, 0.0]])
        fine_count, side_count = 8192, 81
        fine_rotation = amplitude * np.sin(
            harmonic * 2.0 * np.pi * np.arange(fine_count) / fine_count
        )
        along, edge = np.linspace(-1.0, 1.0, side_count), np.ones(side_count)
        across_normal = 0.5 * width * np.concatenate([along, along, edge, -edge])
        across_binormal = 0.5 * height * np.concatenate([edge, -edge, along, along])
        pack = cKDTree(
            (
                np.asarray(bforge.curve_position(coil, fine_count))[:, None, :]
                + across_normal[None, :, None]
                * np.asarray(bforge.winding_pack_normal(coil, fine_count, fine_rotation))[
                    :, None, :
                ]
                + across_binormal[None, :, None]
                * np.asarray(bforge.winding_pack_binormal(coil, fine_count, fine_rotation))[
                    :, None, :
                ]
            ).reshape(-1, 3)
        )
        half_diagonal = 0.5 * float(np.hypot(width, height))
        _, _, factor = circle_bounds(radius, harmonic, amplitude, (width, height), point_count)
        for beyond_the_corners in BESIDE_DISTANCES:
            shell_radius = half_diagonal + beyond_the_corners
            centre = np.asarray(bforge.curve_position(coil, 331))
            points = (
                centre[:, None, :]
                + shell_radius
                * (
                    np.cos(around)[None, :, None]
                    * np.asarray(bforge.winding_pack_normal(coil, 331, 0.0))[:, None, :]
                    + np.sin(around)[None, :, None]
                    * np.asarray(bforge.winding_pack_binormal(coil, 331, 0.0))[:, None, :]
                )
            ).reshape(-1, 3)
            to_the_pack = pack.query(points)[0]
            ratios = []
            for count in (point_count, 4 * point_count):
                rotation = amplitude * np.sin(harmonic * 2.0 * np.pi * np.arange(count) / count)
                gaps = gaps_to_the_pieces(coil, count, (width, height), rotation, points)
                ratios.append(float(np.max(gaps / to_the_pack)))
            sys.stdout.write(
                f"radius {radius} m, {width} m by {height} m, points {beyond_the_corners} m "
                f"beyond the corners: the gap is at most {ratios[0]:.4f} times the distance to "
                f"the pack with {point_count} points and {ratios[1]:.4f} times with "
                f"{4 * point_count}, where the factor is {factor:.4f}\n"
            )


def swept_bounds(
    coil: np.ndarray,
    rotation: tuple[float, int, float],
    sides: tuple[float, float],
    point_count: int,
) -> tuple[float, float, float, float]:
    """Return the bounds of section 12.1 for one coil of the comparison of section 12.8.

    Parameters
    ----------
    coil : np.ndarray
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``.
    rotation : tuple[float, int, float]
        Amplitude, in rad, number of periods and phase, in rad, of the rotation of the
        winding pack around the coil.
    sides : tuple[float, float]
        The two sides of the winding pack, in m.
    point_count : int
        Number of points on the coil.

    Returns
    -------
    tuple[float, float, float, float]
        The largest of each over ``BOUND_GRID`` points of the coil: the bound on the
        bend, on the twist and on a line, in m, and the factor beside the winding pack,
        dimensionless.
    """
    amplitude, harmonic, phase = rotation
    step = 2.0 * np.pi / BOUND_GRID
    parameter = step * np.arange(BOUND_GRID)
    fine_rotation = amplitude * np.sin(harmonic * parameter + phase)

    def along_the_coil(values: np.ndarray) -> np.ndarray:
        """Return the derivative in the curve parameter, by central differences."""
        return (np.roll(values, -1, axis=0) - np.roll(values, 1, axis=0)) / (2.0 * step)

    speed = np.linalg.norm(
        along_the_coil(np.asarray(bforge.curve_position(coil, BOUND_GRID))), axis=-1
    )
    curvature = np.asarray(bforge.curve_curvature(coil, BOUND_GRID))
    normal = np.asarray(bforge.winding_pack_normal(coil, BOUND_GRID, fine_rotation))
    binormal = np.asarray(bforge.winding_pack_binormal(coil, BOUND_GRID, fine_rotation))
    turn_rate = np.sum(along_the_coil(normal) * binormal, axis=-1)
    turn_change = along_the_coil(turn_rate)
    rate_per_length = turn_rate / speed
    rate_change_per_length = along_the_coil(rate_per_length) / speed
    half_diagonal = 0.5 * float(np.hypot(*sides))
    spacing = 2.0 * np.pi * speed / point_count
    bend = spacing**2 * curvature / 8.0 * (1.0 + curvature * half_diagonal)
    twist = np.abs(turn_change) * (2.0 * np.pi / point_count) ** 2 / 16.0 * max(sides)
    line = (
        spacing**2
        / 8.0
        * (
            curvature * (1.0 + curvature * half_diagonal)
            + (np.abs(rate_change_per_length) + rate_per_length**2) * half_diagonal
        )
    )
    beside = np.hypot(1.0, rate_per_length * half_diagonal / (1.0 - curvature * half_diagonal))
    return float(np.max(bend)), float(np.max(twist)), float(np.max(line)), float(np.max(beside))


def print_swept() -> None:
    """Print the clearances of published coils beside the distances of their swept packs."""
    for case in json.loads(SWEPT_PACKS.read_text()):
        width, ratio = case["winding_pack_width"], case["winding_pack_ratio"]
        amplitude, harmonic, phase = case["rotation"]
        coils = [np.array(coil) for coil in case["coefficients"]]
        length = 1.0e-3 * width
        for index, swept in enumerate(case["distances"]):
            pair = np.stack(coils[index : index + 2])
            for point_count in SWEPT_POINT_COUNTS:
                rotation = amplitude * np.sin(
                    harmonic * 2.0 * np.pi * np.arange(point_count) / point_count + phase
                )
                clearance = float(
                    bforge.winding_pack_set_coil_clearance(
                        pair, point_count, width, ratio, rotation, SWEPT_SIDE_POINT_COUNT, length
                    )
                )
                bounds = [
                    swept_bounds(
                        coil, (amplitude, harmonic, phase), (width, width / ratio), point_count
                    )
                    for coil in pair
                ]
                bend, twist, line, beside = (max(part) for part in zip(*bounds, strict=True))
                count = 8 * SWEPT_SIDE_POINT_COUNT * point_count * (point_count + 1)
                lowest = swept - bend - twist - line - length * np.log(count) - 1.0e-4 * width
                highest = (
                    beside * swept
                    + bend
                    + twist
                    + line
                    + (0.25 * width) ** 2 / (8.0 * swept)
                    + 1.0e-4 * width
                )
                verdict = "within" if lowest <= clearance <= highest else "OUTSIDE"
                sys.stdout.write(
                    f"{case['name']} coils {index + 1} and {index + 2}, {point_count} points: "
                    f"swept {swept:.6f} m, clearance {clearance:.6f} m, difference "
                    f"{clearance - swept:+.2e} m, allowed {lowest - swept:+.2e} to "
                    f"{highest - swept:+.2e} m ({verdict}): bend {bend:.2e}, twist {twist:.2e}, "
                    f"line {line:.2e} m, factor {beside:.4f}\n"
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


def lines_past_a_corner(
    coil: np.ndarray, point_count: int, case: tuple[int, float, float, float]
) -> tuple[np.ndarray, np.ndarray]:
    """Return the two ends of random straight lines that pass a corner of a winding pack.

    Parameters
    ----------
    coil : np.ndarray
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``.
    point_count : int
        Number of points on the coil, which sets the length of the lines.
    case : tuple[int, float, float, float]
        Number of periods and amplitude, in rad, of the rotation of the winding pack,
        and its two sides, in m.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        The first end and the other end of each of ``SEARCH_LINE_COUNT`` lines, in m,
        each of shape ``(SEARCH_LINE_COUNT, 3)``. Each line passes through a point up
        to 0.03 m inside or outside each of the two sides that meet in a corner, in a
        cross-section chosen at random, in a direction chosen at random, and is 0.5 to
        1.5 spacings of the points long.
    """
    harmonic, amplitude, width, height = case
    random = np.random.default_rng(0)
    fine_count = 16384
    chosen = random.integers(0, fine_count, SEARCH_LINE_COUNT)
    fine_rotation = amplitude * np.sin(harmonic * 2.0 * np.pi * np.arange(fine_count) / fine_count)
    centre = np.asarray(bforge.curve_position(coil, fine_count))[chosen]
    normal = np.asarray(bforge.winding_pack_normal(coil, fine_count, fine_rotation))[chosen]
    binormal = np.asarray(bforge.winding_pack_binormal(coil, fine_count, fine_rotation))[chosen]
    corner = random.choice([-1.0, 1.0], (SEARCH_LINE_COUNT, 2))
    depth = random.uniform(-0.03, 0.03, (SEARCH_LINE_COUNT, 2))
    through = (
        centre
        + corner[:, :1] * (0.5 * width - depth[:, :1]) * normal
        + corner[:, 1:] * (0.5 * height - depth[:, 1:]) * binormal
    )
    direction = random.normal(size=(SEARCH_LINE_COUNT, 3))
    direction /= np.linalg.norm(direction, axis=1, keepdims=True)
    spacing = 2.0 * np.pi * float(coil[2, 0]) / point_count
    length = spacing * random.uniform(0.5, 1.5, (SEARCH_LINE_COUNT, 1))
    before = random.uniform(0.0, 1.0, (SEARCH_LINE_COUNT, 1))
    return through - before * length * direction, through + (1.0 - before) * length * direction


def print_search() -> None:
    """Print how far above the lowest place of a line the place of the search is."""
    radius, harmonic, amplitude, width, height, _ = CORNER_CASES[0]
    coil = np.array([[0.0, 0.0, 0.0], [0.0, radius, 0.0], [radius, 0.0, 0.0]])
    half_sides = (jnp.asarray(0.5 * width), jnp.asarray(0.5 * height))
    for point_count in SEARCH_POINT_COUNTS:
        rotation = amplitude * np.sin(harmonic * 2.0 * np.pi * np.arange(point_count) / point_count)
        pieces = tuple(
            part[0]
            for part in clearance._winding_pack_pieces(
                jnp.asarray(coil)[None], point_count, jnp.asarray(rotation)[None]
            )
        )
        numbers = pieces[4:]

        def gap_of(position: jax.Array, pieces=pieces, numbers=numbers) -> jax.Array:
            """Return the smallest gap from each point to the pieces."""
            frames = clearance._in_frames(position, pieces)
            return jnp.min(clearance._piece_gaps(frames, numbers, half_sides), axis=-1)

        def lowest_of(first: jax.Array, last: jax.Array, gap_of=gap_of) -> jax.Array:
            """Return the lowest gap over the places of one line."""
            fraction = jnp.linspace(0.0, 1.0, SEARCH_PLACE_COUNT)
            gaps = gap_of(first + fraction[:, None] * (last - first))
            about = jnp.clip(
                fraction[jnp.argmin(gaps)]
                + jnp.linspace(-1.0, 1.0, SEARCH_PLACE_COUNT) / (SEARCH_PLACE_COUNT - 1),
                0.0,
                1.0,
            )
            return jnp.minimum(
                jnp.min(gaps), jnp.min(gap_of(first + about[:, None] * (last - first)))
            )

        def found(
            first: jax.Array,
            last: jax.Array,
            in_the_frame_of_the_middle: bool,
            pieces=pieces,
            numbers=numbers,
            gap_of=gap_of,
        ) -> jax.Array:
            """Return the lowest gap that a search finds for each line."""
            start = clearance._in_frames(first, pieces)
            end = clearance._in_frames(last, pieces)
            if in_the_frame_of_the_middle:
                step = tuple(end[axis] - start[axis] for axis in range(3))
                low, high = clearance._part_between_ends(start, end, numbers)
                middle = 0.5 * (low + high)
                turn = clearance._turn(
                    tuple(start[axis] + middle * step[axis] for axis in range(3)), numbers
                )
                fraction = jnp.clip(
                    clearance._nearest_to_cross_section(
                        clearance._turned(start[1:], turn),
                        clearance._turned(step[1:], turn),
                        half_sides,
                    ),
                    low,
                    high,
                )
                place = tuple(start[axis] + fraction * step[axis] for axis in range(3))
                gaps = clearance._piece_gaps(place, numbers, half_sides)
            else:
                gaps = clearance._lowest_gaps_of_lines(start, end, numbers, half_sides)
            return jnp.minimum(jnp.min(gaps, axis=-1), jnp.minimum(gap_of(first), gap_of(last)))

        first, last = (
            jnp.asarray(end)
            for end in lines_past_a_corner(coil, point_count, (harmonic, amplitude, width, height))
        )
        lowest = np.asarray(
            jax.lax.map(lambda ends: lowest_of(*ends), (first, last), batch_size=50)
        )
        for name, in_the_frame_of_the_middle in (
            ("the search of the functions", False),
            ("a search in the frame of the middle", True),
        ):
            above = (
                np.asarray(
                    jax.jit(partial(found, in_the_frame_of_the_middle=in_the_frame_of_the_middle))(
                        first, last
                    )
                )
                - lowest
            )
            cut = lowest < 0.0
            missed = cut & (above + lowest > 0.0)
            deepest = float(-np.min(lowest[missed])) if np.any(missed) else 0.0
            sys.stdout.write(
                f"{point_count} points, {name}: above the lowest place by {np.max(above):.2e} m "
                f"at the most and {np.quantile(above, 0.99):.2e} m at 99 of 100 lines. Of "
                f"{int(np.sum(cut))} lines that cut the winding pack, {int(np.sum(missed))} "
                f"have a positive gap, the deepest of them {deepest:.2e} m inside\n"
            )


def circles_that_cross(radii: tuple[float, float], gap: float) -> np.ndarray:
    """Return two circles that pass each other at a right angle, each turned by half a step.

    Parameters
    ----------
    radii : tuple[float, float]
        Radii of the two circles, in m.
    gap : float
        Distance between their nearest places, in m.

    Returns
    -------
    np.ndarray
        Fourier coefficients of the two centre lines, in m, of shape ``(2, 3, 3)``. The
        first circle lies in the plane z = 0 about the origin and the second in the plane
        y = 0, with its nearest place at the gap from that of the first along x. The
        nearest place of each lies midway between two of its ``IN_PLANE_POINT_COUNT``
        points.
    """
    first_radius, second_radius = radii
    half_step = np.pi / IN_PLANE_POINT_COUNT
    phase = np.pi + half_step
    return np.array(
        [
            [
                [0.0, 0.0, 0.0],
                [-first_radius * np.sin(half_step), first_radius * np.cos(half_step), 0.0],
                [first_radius * np.cos(half_step), first_radius * np.sin(half_step), 0.0],
            ],
            [
                [first_radius + second_radius + gap, 0.0, 0.0],
                [-second_radius * np.sin(phase), 0.0, second_radius * np.cos(phase)],
                [second_radius * np.cos(phase), 0.0, second_radius * np.sin(phase)],
            ],
        ]
    )


def print_in_plane() -> None:
    """Print at how many gaps the clearance without sides leaves its closed form."""
    clear = jax.jit(
        lambda coil_set, rotation, length: bforge.winding_pack_set_coil_clearance(
            coil_set, IN_PLANE_POINT_COUNT, 0.0, 1.0, rotation, IN_PLANE_SIDE_POINT_COUNT, length
        )
    )
    half_step = np.pi / IN_PLANE_POINT_COUNT
    for radii in IN_PLANE_RADII:
        smaller, larger = min(radii), max(radii)
        chord_count = 2 if smaller == larger else 1
        for name, (scale, is_turned, shift) in IN_PLANE_MOVES.items():
            matrix = scale * (IN_PLANE_TURN if is_turned else np.eye(3))
            length = scale * IN_PLANE_LENGTH
            counts = []
            furthest = 0.0
            for rotation in IN_PLANE_ROTATIONS:
                count = 0
                for gap in IN_PLANE_GAPS:
                    coil_set = circles_that_cross(radii, gap) @ matrix.T
                    coil_set[:, 0, :] += np.asarray(shift)
                    lowest_gap = (
                        gap
                        + smaller * (1.0 - np.cos(half_step))
                        - larger * (1.0 / np.cos(half_step) - 1.0)
                    )
                    expected = scale * lowest_gap - length * np.log(
                        4 * IN_PLANE_SIDE_POINT_COUNT * chord_count
                    )
                    relative_difference = abs(
                        float(clear(coil_set, rotation, length)) / expected - 1.0
                    )
                    # A chord that is not counted leaves the closed form by l ln 2, which
                    # is 1e-9 to 1.4e-8 of it, or by 2.4 mm at the size as given. The
                    # section validation-a-line-in-the-plane-of-an-end of docs/validation.md
                    # has the one row in which `main` is off by another amount.
                    if relative_difference > 1.0e-10:
                        count += 1
                    else:
                        furthest = max(furthest, relative_difference)
                counts.append(count)
            sys.stdout.write(
                f"radii {radii[0]:g} m and {radii[1]:g} m, {name}: off the closed form at "
                f"{', '.join(str(count) for count in counts)} of {len(IN_PLANE_GAPS)} gaps with a "
                f"rotation of {', '.join(f'{rotation:g}' for rotation in IN_PLANE_ROTATIONS)} rad, "
                f"and within {furthest:.1e} of it at the others\n"
            )


MODES = {
    "cost": print_costs,
    "slope": print_slopes,
    "pinned": print_pinned,
    "plus": print_plus_signs,
    "finer": print_finer_grids,
    "corners": print_corners,
    "beside": print_beside,
    "swept": print_swept,
    "search": print_search,
    "in_plane": print_in_plane,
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
