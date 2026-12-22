r"""Compare the magnetic axis of ``bforge`` with closed lines of SciPy on random coil sets.

Section 20.8 of ``docs/validation.md`` has the case and its tolerances. Run it from the root
of the repository::

    uv run python -W ignore validation/axis_scan.py
    uv run python -W ignore validation/axis_scan.py 0 16

It draws a coil set for each seed of a range, 114000 to 114800 without arguments, and asks
``magnetic_axis`` of ``bforge._axis`` for its axis. Then it looks for the closed field lines of
the set itself: it follows lines from places on both sides of the centre line of the boundary
through half a field period, and lets SciPy find each closed one between two of them, with the
map of the lines beside it through a whole field period. It prints how the two agree, how many
axes the solver misses, what the limit on the distance from the centre line keeps out, and how
far the centre line may be from an axis for the solver to find it.

The field of the closed lines is a sum of Biot and Savart that takes nothing from ``bforge``:
that of ``tests/test_axis.py``, which this script loads by its path, and one of its own for
many lines at once. It runs in as many processes as there are pairs of a number of field
periods and of coils, up to ``PROCESS_COUNT`` at a time, for about five minutes.
"""

import importlib.util
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray
from scipy.optimize import brentq

import bforge
from bforge._axis import magnetic_axis

FloatArray = NDArray[np.float64]

REPOSITORY = Path(__file__).resolve().parent.parent
FIRST_SEED, END_SEED = 114000, 114800
PROCESS_COUNT = 4
# Number of field periods and of coils in half of one, which the seeds take in turn.
SHAPES = ((1, 3), (1, 5), (2, 2), (2, 3), (3, 1), (3, 2), (5, 1), (5, 2))
POINT_COUNT = 64
# The ranges that the coils are drawn from, in m, A and the unit of the minor radius over the
# radius of the coils.
COIL_RADII = (0.25, 0.5)
LARGEST_WINDING = 0.05
LARGEST_LEAN = 0.12
HARMONIC_DEVIATION = 0.01
CURRENTS = (0.8e5, 1.2e5)
MINOR_RADIUS_RATIO = 0.4
# Lines that are followed from one minor radius inside the centre line to one outside it, the
# Runge-Kutta steps of each, and how near a coil a line is given up, in m.
LINE_COUNT = 41
STEP_COUNT = 200
LEAST_CLEARANCE = 0.03
# How far to each side of the solver's line the closed one of SciPy is looked for, in m.
SAME_LINE = 1.0e-4
# The margin of the solver on the residue.
RESIDUE_MARGIN = 2.5e-7
DIFFERENCE_STEP = 1.0e-5
WIDE_MINOR_RADIUS = 1.0
CENTRE_LINE_MOVES = (0.01, 0.02, 0.05)
# Changes of the terms of the centre line that move it by 1 m everywhere: away from the z axis
# and towards it, and with the winding of the coils and against it.
CENTRE_LINE_DIRECTIONS: FloatArray = np.array(
    [
        [[0.0, 0.0], [1.0, 0.0], [0.0, 0.0]],
        [[0.0, 0.0], [-1.0, 0.0], [0.0, 0.0]],
        [[0.0, 0.0], [0.0, 0.0], [1.0, -1.0]],
        [[0.0, 0.0], [0.0, 0.0], [-1.0, 1.0]],
    ]
)
# The names under which the numbers of a `ClosedLine` are kept.
OF_SCIPY = ("residue of SciPy", "distance of SciPy", "strength of SciPy")


class CoilSet(NamedTuple):
    """A coil set drawn at random, and the boundary that the axis is looked for in."""

    base_coils: FloatArray
    """The coils of half a field period, in m, of shape ``(C, 5, 3)``."""
    base_currents: FloatArray
    """Their currents, in A, of shape ``(C,)``."""
    field_periods: int
    """Number of field periods."""
    centre_line: FloatArray
    """The centre line of the boundary, as `magnetic_axis` takes it, in m."""
    minor_radius: float
    """The minor radius of the boundary, in m."""
    change: FloatArray
    """A change of the coils of the length 1 m, for the derivative of the strength."""


class ClosedLine(NamedTuple):
    """A closed field line that SciPy found."""

    residue: float
    """(2 - trace) / 4 with the map of a whole field period, dimensionless."""
    distance: float
    """Its largest distance from the centre line of the boundary, in m."""
    strength: float
    """The mean strength of the field along it, in T."""


def write(line: str) -> None:
    """Write one line to the standard output at once.

    Parameters
    ----------
    line : str
        The line, without its end.
    """
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def axis_tests() -> ModuleType:
    """Import ``tests/test_axis.py``, which is in no package.

    Returns
    -------
    ModuleType
        The module, with the field line that SciPy follows.
    """
    specification = importlib.util.spec_from_file_location(
        "test_axis", REPOSITORY / "tests" / "test_axis.py"
    )
    if specification is None or specification.loader is None:
        raise ImportError("tests/test_axis.py cannot be loaded")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def drawn(seed: int) -> CoilSet:
    """Draw a coil set.

    Parameters
    ----------
    seed : int
        The seed of the draws.

    Returns
    -------
    CoilSet
        Circles whose centres wind about the circle of 1 m with the centre line of the
        boundary, with second harmonics along the toroidal direction that turn with them, and
        random changes of all second harmonics.
    """
    generator = np.random.default_rng(seed)
    field_periods, coil_count = SHAPES[seed % len(SHAPES)]
    coil_radius = generator.uniform(*COIL_RADII)
    winding = generator.uniform(0.0, LARGEST_WINDING)
    lean = generator.uniform(-LARGEST_LEAN, LARGEST_LEAN)
    toroidal_angle = (np.arange(coil_count) + 0.5) * np.pi / (field_periods * coil_count)
    coils = []
    for angle in toroidal_angle:
        radial = np.array([np.cos(angle), np.sin(angle), 0.0])
        frame = np.stack([radial, [-radial[1], radial[0], 0.0], [0.0, 0.0, 1.0]])
        phase = field_periods * angle
        second = generator.normal(scale=HARMONIC_DEVIATION, size=(2, 3))
        second[:, 1] += lean * np.array([np.cos(phase), np.sin(phase)])
        along_frame = [
            [1.0 + winding * np.cos(phase), 0.0, winding * np.sin(phase)],
            [0.0, 0.0, -coil_radius],
            [coil_radius, 0.0, 0.0],
            *second,
        ]
        coils.append(np.asarray(along_frame) @ frame)
    change = generator.normal(size=(coil_count, 5, 3))
    # The height of the centre line is minus the sum of its sine terms.
    centre_line = np.array([[0.0, 0.0], [1.0, 0.0], [winding, -winding]])
    return CoilSet(
        np.stack(coils),
        generator.uniform(*CURRENTS, size=coil_count),
        field_periods,
        centre_line,
        MINOR_RADIUS_RATIO * coil_radius,
        change / np.linalg.norm(change),
    )


def centre_line_at(coil_set: CoilSet, toroidal_angle: FloatArray) -> FloatArray:
    """Evaluate the centre line of the boundary of a set.

    Parameters
    ----------
    coil_set : CoilSet
        The set.
    toroidal_angle : FloatArray
        Toroidal angles, in rad, of shape ``(K,)``.

    Returns
    -------
    FloatArray
        The distance from the ``z`` axis and the height at each angle, in m, of shape
        ``(2, K)``.
    """
    phase = coil_set.field_periods * np.outer(toroidal_angle, [-1.0, 0.0, 1.0])
    return np.stack(
        [
            np.cos(phase) @ coil_set.centre_line[:, 0],
            -np.sin(phase) @ coil_set.centre_line[:, 1],
        ]
    )


def field_at(
    place: FloatArray, position: FloatArray, flow: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Sum the field of the coils at many points at once.

    Parameters
    ----------
    place : FloatArray
        The points, in m, of shape ``(P, 3)``.
    position : FloatArray
        The points of every coil, in m, of shape ``(S, 3)``.
    flow : FloatArray
        The derivatives of the coils there with respect to their parameter times their
        currents, in A m, of shape ``(S, 3)``.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        The field at each point, in T, of shape ``(P, 3)``, and the distance from it to the
        nearest point of a coil, in m, of shape ``(P,)``. The sum of ``f x (x - s) / |x - s|^3``
        is taken as that of ``f / |x - s|^3`` crossed with ``x``, less that of ``f x s /
        |x - s|^3``.
    """
    squared = (
        np.sum(place**2, axis=1)[:, None] + np.sum(position**2, axis=1) - 2.0 * place @ position.T
    )
    weight = squared**-1.5
    field = np.cross(weight @ flow, place) - weight @ np.cross(flow, position)
    factor = bforge.MU_0 / (2.0 * POINT_COUNT)
    return factor * field, np.sqrt(np.min(squared, axis=1))


def end_heights(
    coil_set: CoilSet, starts: FloatArray, sources: tuple[FloatArray, ...]
) -> FloatArray:
    """Follow lines through half a field period with even Runge-Kutta steps of the fourth order.

    Parameters
    ----------
    coil_set : CoilSet
        The set.
    starts : FloatArray
        The distance from the ``z`` axis at which each line starts, at the height zero and the
        toroidal angle zero, in m, of shape ``(L,)``.
    sources : tuple[FloatArray, ...]
        The points of the coils and their flows, as `field_at` takes them.

    Returns
    -------
    FloatArray
        The height of each line at the end, in m, of shape ``(L,)``, and ``nan`` for one that
        came within ``LEAST_CLEARANCE`` of a coil.
    """
    step = np.pi / coil_set.field_periods / STEP_COUNT
    line = np.stack([starts, np.zeros_like(starts)], axis=1)

    def rate(angle: float, line_place: FloatArray) -> FloatArray:
        """Slopes of the lines at one angle, ``nan`` near a coil and after it."""
        radial = np.array([np.cos(angle), np.sin(angle), 0.0])
        place = line_place[:, :1] * radial + line_place[:, 1:] * np.array([0.0, 0.0, 1.0])
        field, clearance = field_at(place, *sources)
        toroidal_field = field[:, 1] * radial[0] - field[:, 0] * radial[1]
        slope = np.stack([field @ radial, field[:, 2]], axis=1) / toroidal_field[:, None]
        slope[~(clearance > LEAST_CLEARANCE)] = np.nan
        return line_place[:, :1] * slope

    for index in range(STEP_COUNT):
        angle = index * step
        first = rate(angle, line)
        second = rate(angle + 0.5 * step, line + 0.5 * step * first)
        third = rate(angle + 0.5 * step, line + 0.5 * step * second)
        fourth = rate(angle + step, line + step * third)
        line = line + step / 6.0 * (first + 2.0 * second + 2.0 * third + fourth)
    return line[:, 1]


def closed_line(
    tests: ModuleType,
    coil_set: CoilSet,
    sources: tuple[FloatArray, ...],
    lower: float,
    upper: float,
) -> ClosedLine | None:
    """Let SciPy find the closed line that starts between two distances from the z axis.

    Parameters
    ----------
    tests : ModuleType
        The module of ``tests/test_axis.py``.
    coil_set : CoilSet
        The set.
    sources : tuple[FloatArray, ...]
        The points of the coils and their flows.
    lower, upper : float
        The two distances, in m.

    Returns
    -------
    ClosedLine | None
        The line, or None if the heights at the end of half a field period have the same sign
        from both, or a line between them cannot be followed.
    """
    half_period = np.pi / coil_set.field_periods
    node, weight = np.polynomial.legendre.leggauss(64)
    angles = np.append(0.5 * half_period * (node + 1.0), [half_period, 2.0 * half_period])

    def height(distance: float) -> float:
        """Height at the end of half a field period of the line from one distance, in m."""
        end = tests.followed(sources, distance, np.array([half_period]))
        if end.size == 0:
            raise ArithmeticError("the line runs into a coil")
        return float(end[1, -1])

    try:
        if height(lower) * height(upper) > 0.0:
            return None
        path = tests.followed(sources, brentq(height, lower, upper, xtol=1e-14), angles)
    except ArithmeticError:
        return None
    if path.size < 7 * angles.size:
        return None
    at_the_nodes = path[:, :-2]
    place = np.stack(
        [
            at_the_nodes[0] * np.cos(angles[:-2]),
            at_the_nodes[0] * np.sin(angles[:-2]),
            at_the_nodes[1],
        ],
        axis=1,
    )
    strength = np.linalg.norm(field_at(place, *sources)[0], axis=1)
    length_rate = np.array(
        [
            tests.line_rate(angle, state, *sources)[2]
            for angle, state in zip(angles[:-2], at_the_nodes.T, strict=True)
        ]
    )
    offset = path[:2, :-1] - centre_line_at(coil_set, angles[:-1])
    return ClosedLine(
        residue=float((2.0 - path[3, -1] - path[6, -1]) / 4.0),
        distance=float(np.max(np.hypot(*offset))),
        strength=float(np.sum(weight * strength * length_rate) / np.sum(weight * length_rate)),
    )


def lines_of(
    tests: ModuleType, coil_set: CoilSet, sources: tuple[FloatArray, ...]
) -> list[ClosedLine]:
    """Find the closed lines of a set within the minor radius of the centre line.

    Parameters
    ----------
    tests : ModuleType
        The module of ``tests/test_axis.py``.
    coil_set : CoilSet
        The set.
    sources : tuple[FloatArray, ...]
        The points of the coils and their flows.

    Returns
    -------
    list[ClosedLine]
        Those between two neighbours of the lines followed, the nearest to the centre line
        first.
    """
    middle = centre_line_at(coil_set, np.zeros(1))[0, 0]
    reach = coil_set.minor_radius
    starts = np.linspace(middle - reach, middle + reach, LINE_COUNT)
    heights = end_heights(coil_set, starts, sources)
    found = [
        closed_line(tests, coil_set, sources, starts[index], starts[index + 1])
        for index in np.flatnonzero(heights[:-1] * heights[1:] < 0.0)
    ]
    within = [line for line in found if line is not None and line.distance <= reach]
    return sorted(within, key=lambda line: line.distance)


def solved(
    base_coils: jax.Array, coil_set: CoilSet, centre_line: jax.Array, minor_radius: jax.Array
) -> tuple[jax.Array, tuple[jax.Array, jax.Array]]:
    """Ask the solver for the axis of a set, and take the field strength along it.

    Parameters
    ----------
    base_coils : jax.Array
        The coils of half a field period, in m, in the place of those of the set.
    coil_set : CoilSet
        The set.
    centre_line, minor_radius : jax.Array
        Where to look for the axis, in m, in the place of the boundary of the set.

    Returns
    -------
    tuple[jax.Array, tuple[jax.Array, jax.Array]]
        The strength, in T, and with it the points of the axis, in m, and the residue.
    """
    field_periods = coil_set.field_periods
    coils = bforge.symmetric_coil_set(base_coils, field_periods)
    currents = bforge.symmetric_coil_currents(coil_set.base_currents, field_periods)
    position, line_element, residue = magnetic_axis(
        coils, POINT_COUNT, currents, field_periods, centre_line, minor_radius
    )
    field = bforge.curve_set_magnetic_field(coils, POINT_COUNT, currents, position)
    length = jnp.linalg.norm(line_element, axis=1)
    strength = jnp.sum(jnp.linalg.norm(field, axis=1) * length) / jnp.sum(length)
    return strength, (position, residue)


def farthest_from_centre_line(coil_set: CoilSet, position: jax.Array) -> float:
    """Give the largest distance of the points of a line from the centre line of the boundary.

    Parameters
    ----------
    coil_set : CoilSet
        The set.
    position : jax.Array
        The points, in m, of shape ``(K, 3)``.

    Returns
    -------
    float
        The largest distance, at the same toroidal angle, in m.
    """
    points = np.asarray(position)
    line = np.stack([np.hypot(points[:, 0], points[:, 1]), points[:, 2]])
    offset = line - centre_line_at(coil_set, np.arctan2(points[:, 1], points[:, 0]))
    return float(np.max(np.hypot(*offset)))


def judged(shape_index: int, seeds: range) -> list[dict[str, float]]:
    """Compare the solver with SciPy on the sets of one shape.

    Parameters
    ----------
    shape_index : int
        The place of the shape in ``SHAPES``.
    seeds : range
        The seeds of all shapes, of which this takes its own.

    Returns
    -------
    list[dict[str, float]]
        For each set the numbers that `show` reads, by name.
    """
    tests = axis_tests()
    periods = SHAPES[shape_index][0]

    # The number of field periods sets the shapes of the arrays, so it is no traced value.
    @jax.jit
    def solve(coils: jax.Array, coil_set: CoilSet, line: jax.Array, reach: jax.Array) -> tuple:
        """Call `solved` with the number of field periods of the shape."""
        return solved(coils, coil_set._replace(field_periods=periods), line, reach)

    gradient = jax.jit(jax.grad(lambda *given: solve(*given)[0]))
    rows = []
    for seed in seeds:
        if seed % len(SHAPES) != shape_index:
            continue
        coil_set = drawn(seed)
        coils, line, reach = coil_set.base_coils, coil_set.centre_line, coil_set.minor_radius
        strength, (position, residue) = solve(coils, coil_set, line, reach)
        sources = tests.sources(
            np.asarray(bforge.symmetric_coil_set(coils, periods)),
            np.asarray(bforge.symmetric_coil_currents(coil_set.base_currents, periods)),
        )
        closed = lines_of(tests, coil_set, sources)
        is_axis = [RESIDUE_MARGIN < one.residue < 1.0 for one in closed]
        row = {
            "seed": seed,
            "strength": float(strength),
            "residue": float(residue),
            "closed lines": len(closed),
            "axes": sum(is_axis),
            "nearest is an axis": float(any(is_axis[:1])),
        }
        rows.append(row)
        wide, (wide_position, _) = solve(coils, coil_set, line, WIDE_MINOR_RADIUS)
        if np.isfinite(float(wide)):
            row["wide distance"] = farthest_from_centre_line(coil_set, wide_position)
            row["is beyond"] = float(row["wide distance"] > reach)
        if not np.isfinite(row["strength"]):
            continue
        start = float(np.hypot(*position[0, :2]))
        same = closed_line(tests, coil_set, sources, start - SAME_LINE, start + SAME_LINE)
        if same is not None:
            row |= dict(zip(OF_SCIPY, same, strict=True))
            row["is right"] = float(0.0 < same.residue < 1.0 and same.distance <= reach)
        slope = np.sum(np.asarray(gradient(coils, coil_set, line, reach)) * coil_set.change)
        ahead, behind = (
            float(solve(coils + step * coil_set.change, coil_set, line, reach)[0])
            for step in (DIFFERENCE_STEP, -DIFFERENCE_STEP)
        )
        row["slope"] = float(slope)
        row["difference"] = (ahead - behind) / (2.0 * DIFFERENCE_STEP)
        for move in CENTRE_LINE_MOVES:
            from_there = [
                float(solve(coils, coil_set, line + move * direction, reach)[0])
                for direction in CENTRE_LINE_DIRECTIONS
            ]
            row[f"found from {move} m"] = float(np.sum(np.isfinite(from_there)))
    return rows


def show(rows: list[dict[str, float]]) -> None:
    """Print how the solver and SciPy agree, and what the solver misses.

    Parameters
    ----------
    rows : list[dict[str, float]]
        What `judged` gives for every set.
    """

    def column(name: str, among: list[dict[str, float]]) -> FloatArray:
        """Give one number of each set, ``nan`` where it has none."""
        return np.array([row.get(name, np.nan) for row in among])

    def count(among: list[dict[str, float]]) -> str:
        """Give the number of some sets, with their seeds if they are few."""
        seeds = ", ".join(f"{row['seed']}" for row in among)
        return f"{len(among)} (seeds {seeds})" if 0 < len(among) <= 30 else f"{len(among)}"

    finite = [row for row in rows if np.isfinite(row["strength"])]
    write(f"{len(rows)} sets, {len(finite)} with a finite strength")
    wrong = [row for row in finite if not row.get("is right", 0.0)]
    write(f"  without an axis within the minor radius by SciPy: {count(wrong)}")
    for name, off in (
        ("residue", column("residue", finite) - column("residue of SciPy", finite)),
        ("strength", column("strength", finite) / column("strength of SciPy", finite) - 1.0),
        ("derivative", column("slope", finite) / column("difference", finite) - 1.0),
    ):
        worst = int(np.argmax(np.abs(off)))
        write(
            f"  {name} off by at most {abs(off[worst]):.1e} (seed {finite[worst]['seed']}), "
            f"median {np.median(np.abs(off)):.1e}"
        )

    others = [row for row in rows if not np.isfinite(row["strength"])]
    no_line = [row for row in others if not row["closed lines"]]
    no_axis = [row for row in others if row["closed lines"] and not row["axes"]]
    write(f"{len(others)} with a strength of nan")
    write(f"  no closed line within the minor radius: {len(no_line)}")
    write(f"  closed lines there, and none of them an axis: {len(no_axis)}")
    for name, is_nearest in (("the nearest closed line", 1.0), ("behind a hyperbolic line", 0.0)):
        found, missed = (
            [row for row in among if row["axes"] and row["nearest is an axis"] == is_nearest]
            for among in (finite, others)
        )
        write(f"an axis there, {name}: {len(found)} found, missed {count(missed)}")

    beyond = [row for row in rows if row.get("is beyond", 0.0)]
    write(
        f"with a minor radius of {WIDE_MINOR_RADIUS} m: "
        f"{np.sum(np.isfinite(column('wide distance', rows)))} finite strengths, of which "
        f"{len(beyond)} along an axis beyond the minor radius of the set, up to "
        f"{np.max(column('wide distance', beyond), initial=0.0):.2f} m from the centre line"
    )
    for move in CENTRE_LINE_MOVES:
        found_count = np.sum(column(f"found from {move} m", finite))
        searches = len(CENTRE_LINE_DIRECTIONS) * len(finite)
        write(f"from centre lines {move} m away: an axis in {found_count:.0f} of {searches}")


def main(arguments: list[str]) -> None:
    """Draw the sets, compare them in several processes and print the result.

    Parameters
    ----------
    arguments : list[str]
        The first seed and the one after the last, or nothing.
    """
    first, end = map(int, arguments) if arguments else (FIRST_SEED, END_SEED)
    with ProcessPoolExecutor(PROCESS_COUNT) as pool:
        of_each_shape = pool.map(partial(judged, seeds=range(first, end)), range(len(SHAPES)))
        show([row for rows in of_each_shape for row in rows])


if __name__ == "__main__":
    main(sys.argv[1:])
