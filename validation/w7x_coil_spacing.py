r"""The gap between the coils of Wendelstein 7-X at four times their size, and the plant's line.

Section 21.4 of ``docs/validation.md`` has the case and its tolerances. Run it from the root
of the repository::

    uv run python -W ignore validation/w7x_coil_spacing.py gaps
    uv run python -W ignore validation/w7x_coil_spacing.py table
    uv run python -W ignore validation/w7x_coil_spacing.py turned

``gaps`` takes the three numbers of the plant's ``coil_coil_gap`` at the winding pack of the
design, on the first grid, and prints the plant against ``coil_coil_clearance`` at that winding
pack and at the eight next to it, ``coil_coil_clearance`` against a sampling of the surfaces at five
winding packs, and the clearance of the bare winding packs less their insulation and cases
beside that of the boxes. ``table`` prints, for each of the three grids, the three numbers, the
plant at the design, and the plant against ``coil_coil_clearance`` on that grid and against the
sampling over 36 winding packs, with what Eq. (57) of Lion et al. (2021) gives for each.
``turned`` prints the gap of the design with every winding pack turned about its centre line.
On the maintainer's Mac ``table`` took 4.6 GB at the most, on its last grid, ``gaps`` 1.7 GB
and ``turned`` 0.9 GB.

A coil is a box: its winding pack inside 0.06 m of case and 0.018 m of insulation. The
sampling takes the coils from the file alone, with NumPy: its own Fourier series, images and
frames, and straight boxes about more cross-sections, with the gaps taken from more places.
The boxes are those that stood for a winding pack in `winding_pack_set_coil_clearance` when
this script was written. That function takes pieces that turn with the winding pack, and the
lines between their places, since. So the sampling sets ``coil_coil_clearance`` on its grid
against boxes on a finer one, and neither against the winding pack. It takes nothing from
``bforge``: the major radius of the boundary, with which both sides bring the coils to a major
radius of 22 m, is worked out here as well.

The coils and the boundary are those of ``validation/w7x_plant.py``, which this script loads
by its path and which reads them from ``.reference/papers/``. Neither file is committed. It is
no test: it imports ``bforge``.
"""

import importlib.util
import sys
from collections.abc import Callable
from pathlib import Path
from types import ModuleType
from typing import NamedTuple

import jax
import numpy as np
from numpy.typing import NDArray

import bforge

FloatArray = NDArray[np.float64]
IndexArray = NDArray[np.intp]

# The design: its major radius, the radial and the toroidal side of its winding pack and the
# case and the insulation on each side of it, in m.
MAJOR_RADIUS = 22.0
PACK = (0.5, 0.676)
CASE = 0.06
INSULATION = 0.018
COVER = 2.0 * (CASE + INSULATION)
# Points on a coil and places on a side. No grid holds the points of another.
COIL_GRIDS = ((128, 9), (200, 11), (480, 15))
SAMPLING_GRID = (1024, 21)
# The winding packs of the scratch table of 2026-12-22: radial by toroidal side, in m.
DEPTHS = (0.35, 0.40, 0.45, 0.50, 0.55, 0.60)
WIDTHS = (0.50, 0.55, 0.60, 0.65, 0.676, 0.75)
TABLE_PACKS = tuple((depth, width) for depth in DEPTHS for width in WIDTHS)
# The eight winding packs whose sides are those of the design or 0.05 m from them.
NEAR_PACKS = tuple(
    (PACK[0] + depth_step, PACK[1] + width_step)
    for depth_step in (-0.05, 0.0, 0.05)
    for width_step in (-0.05, 0.0, 0.05)
    if (depth_step, width_step) != (0.0, 0.0)
)
SAMPLED_PACKS = ((0.35, 0.676), (0.5, 0.676), (0.6, 0.676), (0.35, 0.54), (0.6, 0.47))
ROTATIONS = (-45.0, -30.0, -15.0, 0.0, 15.0, 30.0, 45.0)
# Largest number of places that the sampling sets against a coil at once.
BATCH = 4000
# One point in so many of a coil is taken where the sampling looks for the coils that are near.
COARSE_STEP = 4


class Line(NamedTuple):
    """The centre line of a coil at the ``N`` points that are sampled on it.

    Attributes
    ----------
    points : FloatArray
        The points, in m, of shape ``(N, 3)``.
    tangent : FloatArray
        Unit tangent, of shape ``(N, 3)``.
    normal : FloatArray
        Normal of the centroid frame, of shape ``(N, 3)``.
    binormal : FloatArray
        Binormal of the centroid frame, of shape ``(N, 3)``.
    curvature : FloatArray
        Curvature vector, in 1/m, of shape ``(N, 3)``.
    spacing : FloatArray
        Spacing of the points along the coil, in m, of shape ``(N,)``.
    """

    points: FloatArray
    tangent: FloatArray
    normal: FloatArray
    binormal: FloatArray
    curvature: FloatArray
    spacing: FloatArray


# Two coils with the distances between their points.
Pair = tuple[Line, Line, FloatArray]


def w7x_script() -> ModuleType:
    """Import ``validation/w7x_plant.py``, which reads the coils and the boundary.

    Returns
    -------
    ModuleType
        The module, with the readers and the assembly of section 20.4.
    """
    specification = importlib.util.spec_from_file_location(
        "w7x_plant", Path(__file__).with_name("w7x_plant.py")
    )
    if specification is None or specification.loader is None:
        raise ImportError("validation/w7x_plant.py cannot be loaded")
    module = importlib.util.module_from_spec(specification)
    # The dataclasses of the module look themselves up by this name.
    sys.modules["w7x_plant"] = module
    specification.loader.exec_module(module)
    return module


case = w7x_script()
write = case.write


def boundary_major_radius() -> float:
    """Work out the major radius of the boundary of the machine, with NumPy alone.

    Returns
    -------
    float
        The major radius of the circular torus with the volume of the boundary and the mean
        area of its cross-sections, in m: that volume over ``2 pi`` times that area, which is
        the ``major_radius`` of `stellarator_coils` (section 20.1 of ``docs/validation.md``).
    """
    coefficients = case.boundary()
    poloidal_order = np.arange(coefficients.shape[0])
    highest_toroidal = (coefficients.shape[1] - 1) // 2
    toroidal_order = np.arange(-highest_toroidal, highest_toroidal + 1)
    # More angles than three times the highest order: the sums below are then the integrals
    # of their terms, which are of the third degree in the series of the boundary.
    poloidal = 2.0 * np.pi * np.arange(4 * poloidal_order[-1] + 4) / (4 * poloidal_order[-1] + 4)
    toroidal = 2.0 * np.pi * np.arange(4 * highest_toroidal + 4) / (4 * highest_toroidal + 4)
    # The angle of each term, with the toroidal angle times the number of field periods.
    phase = (
        poloidal[:, None, None, None] * poloidal_order[:, None]
        - toroidal[None, :, None, None] * toroidal_order
    )
    radius = np.sum(coefficients[..., 0] * np.cos(phase), axis=(2, 3))
    height_slope = np.sum(
        coefficients[..., 1] * poloidal_order[:, None] * np.cos(phase), axis=(2, 3)
    )
    # Twice the volume and the area, each over the same factors of the steps and of pi.
    return float(0.5 * np.sum(radius**2 * height_slope) / np.sum(radius * height_slope))


def size_ratio() -> float:
    """Give the factor by which the coils are enlarged to the size of the design.

    Returns
    -------
    float
        The major radius of the design over that of the boundary of the machine.
    """
    return MAJOR_RADIUS / boundary_major_radius()


def box_gap(coil_grid: tuple[int, int]) -> Callable[..., float]:
    """Give ``coil_coil_clearance`` of the coils as a function of the sides of a box.

    Parameters
    ----------
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.

    Returns
    -------
    Callable[..., float]
        A function of the radial and the toroidal side of a winding pack at the size of the
        design, in m, and of the angle by which every winding pack is turned, in degrees,
        which is zero if it is left out. It gives the clearance between winding packs of
        those sides, in m at the size of the design.
    """
    coils, values, scale = case.coil_assembly(coil_grid=coil_grid), case.coil_values(), size_ratio()

    @jax.jit
    def clearance(
        radial_side: jax.Array, toroidal_side: jax.Array, rotation: jax.Array
    ) -> jax.Array:
        """Evaluate the coils with a winding pack of the two sides, brought to their size."""
        pack = {
            "winding_pack_width": radial_side / scale,
            "winding_pack_ratio": radial_side / toroidal_side,
            "winding_pack_rotation": rotation,
        }
        return scale * coils.evaluate({**values, **pack})["coil_coil_clearance"]

    return lambda radial_side, toroidal_side, degrees=0.0: float(
        clearance(radial_side, toroidal_side, np.deg2rad(degrees))
    )


def plant_numbers(coil_grid: tuple[int, int]) -> dict[str, jax.Array]:
    """Take the numbers of the plant from the coils at the winding pack of the design.

    Parameters
    ----------
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.

    Returns
    -------
    dict[str, jax.Array]
        The inputs of the plant that `coil_set_reference` gives, in SI units.
    """
    return bforge.coil_set_reference(
        case.coil_assembly(coil_grid=coil_grid),
        case.coil_values(),
        MAJOR_RADIUS,
        PACK[0],
        PACK[0] / PACK[1],
        CASE,
        INSULATION,
    )


def plant_gap(reference: dict[str, jax.Array], depth: float, width: float) -> float:
    """Evaluate the plant's gap between the coils for a winding pack.

    Parameters
    ----------
    reference : dict[str, jax.Array]
        The numbers of `plant_numbers`.
    depth : float
        Radial side of the winding pack, in m.
    width : float
        Its toroidal side, in m.

    Returns
    -------
    float
        `coil_coil_gap` at the major radius of the design, in m.
    """
    return float(
        bforge.coil_coil_gap(
            MAJOR_RADIUS,
            reference["reference_major_radius"],
            bforge.coil_thickness(depth, CASE, INSULATION),
            bforge.coil_toroidal_thickness(depth, depth / width, CASE, INSULATION),
            reference["reference_coil_coil_distance"],
            reference["coil_coil_gap_radial_slope"],
            reference["coil_coil_gap_toroidal_slope"],
        )
    )


def centre_lines(point_count: int) -> list[Line]:
    """Sample every coil of the torus at the size of the design, with NumPy alone.

    Parameters
    ----------
    point_count : int
        Number ``N`` of points on each coil.

    Returns
    -------
    list[Line]
        The fifty coils, the first five those of the file.
    """
    table = size_ratio() * case.modular_coils()
    parameter = 2.0 * np.pi * np.arange(point_count) / point_count
    order = np.arange(1, (table.shape[1] - 1) // 2 + 1)
    sines, cosines = np.sin(np.outer(parameter, order)), np.cos(np.outer(parameter, order))
    lines = []
    for coefficients in table:
        centroid, sine, cosine = coefficients[0], coefficients[1::2], coefficients[2::2]
        place = centroid + sines @ sine + cosines @ cosine
        velocity = (cosines * order) @ sine - (sines * order) @ cosine
        acceleration = -(sines * order**2) @ sine - (cosines * order**2) @ cosine
        speed = np.linalg.norm(velocity, axis=1)[:, None]
        tangent = velocity / speed
        along = np.sum(acceleration * tangent, axis=1)[:, None]
        curvature = (acceleration - along * tangent) / speed**2
        across = place - centroid
        across -= np.sum(across * tangent, axis=1)[:, None] * tangent
        normal = across / np.linalg.norm(across, axis=1)[:, None]
        spacing = speed[:, 0] * 2.0 * np.pi / point_count
        binormal = np.cross(tangent, normal)
        lines.append(Line(place, tangent, normal, binormal, curvature, spacing))
    images = []
    for period in range(case.FIELD_PERIODS):
        angle = 2.0 * np.pi * period / case.FIELD_PERIODS
        turn = np.array(
            [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0, 0, 1.0]]
        )
        for half_turn in (np.eye(3), np.diag([1.0, -1.0, -1.0])):
            move = half_turn @ turn
            images += [
                Line(*(vectors @ move.T for vectors in line[:-1]), spacing=line.spacing)
                for line in lines
            ]
    return images


def point_distances(first_points: FloatArray, second_points: FloatArray) -> FloatArray:
    """Give the distance from every point of one set to every point of another.

    Parameters
    ----------
    first_points : FloatArray
        Points in m, of shape ``(N, 3)``.
    second_points : FloatArray
        Points in m, of shape ``(M, 3)``.

    Returns
    -------
    FloatArray
        The distances, in m, of shape ``(N, M)``.
    """
    return np.linalg.norm(first_points[:, None, :] - second_points[None, :, :], axis=2)


def neighbours(lines: list[Line], largest_side: float) -> list[Pair]:
    """Find the pairs of coils that can be the closest for boxes up to a size.

    Parameters
    ----------
    lines : list[Line]
        The coils of `centre_lines`.
    largest_side : float
        The longest diagonal of a box that will be asked for, in m.

    Returns
    -------
    list[Pair]
        Each of the first five coils with every other coil whose centre line comes within
        the smallest distance of two centre lines plus that diagonal and the spacing of the
        points that are compared, and the distances from each point of the first to one
        point in four of the second, in m, of shape ``(N, N / 4)``.
    """
    pairs = [
        (first, second, point_distances(first.points, second.points[::COARSE_STEP]))
        for first in lines[: case.MODULAR_COIL_COUNT]
        for second in lines
        if second is not first
    ]
    closest = min(float(apart.min()) for _, _, apart in pairs)
    return [
        (first, second, apart)
        for first, second, apart in pairs
        if apart.min() < closest + largest_side + slack_of(first, second)
    ]


def slack_of(first: Line, second: Line) -> float:
    """Bound what the distance between sampled points misses of that between two coils.

    Parameters
    ----------
    first : Line
        The coil whose every point is taken.
    second : Line
        The coil of which one point in `COARSE_STEP` is taken.

    Returns
    -------
    float
        The spacing of the points of the first coil plus that of the points taken of the
        second, in m.
    """
    return float(first.spacing.max() + COARSE_STEP * second.spacing.max())


def turned_frame(line: Line, points: IndexArray, degrees: float) -> tuple[FloatArray, FloatArray]:
    """Turn the centroid frame of a coil about its tangent at some of its points.

    Parameters
    ----------
    line : Line
        One coil of `centre_lines`.
    points : IndexArray
        Indices of the points.
    degrees : float
        Angle of the winding pack from the centroid frame, in degrees.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        The normal and the binormal of the winding pack at those points, as
        `winding_pack_normal` and `winding_pack_binormal` define them.
    """
    cosine, sine = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
    normal, binormal = line.normal[points], line.binormal[points]
    return cosine * normal - sine * binormal, sine * normal + cosine * binormal


def sampled_gap(
    pairs: list[Pair], places: int, radial_side: float, toroidal_side: float, degrees: float = 0.0
) -> float:
    """Sample the smallest gap between the boxes of two coils, with NumPy alone.

    Parameters
    ----------
    pairs : list[Pair]
        The coils of `neighbours`.
    places : int
        Number of places on each side of a cross-section, from corner to corner.
    radial_side : float
        Side of a box along the normal, in m.
    toroidal_side : float
        Side of a box along the binormal, in m.
    degrees : float
        Angle by which every box is turned about its centre line, in degrees.

    Returns
    -------
    float
        The smallest gap from a place on the surface of one of the first five coils to a box
        of another coil, in m, negative inside a box. A box is the straight one that
        `winding_pack_set_coil_clearance` took when this script was written, with its
        half-length and its sign inside. Two cross-sections whose centres are further apart
        than the smallest distance of two centre lines plus the diagonal of a box are not
        compared: their boxes are further apart than the closest two.
    """
    side = np.linspace(-0.5, 0.5, places)
    edge = np.full(places, 0.5)
    fractions = np.stack(
        [np.concatenate([side, side, edge, -edge]), np.concatenate([edge, -edge, side, side])],
        axis=1,
    )
    closest = min(float(apart.min()) for _, _, apart in pairs)
    smallest = np.inf
    for first, second, apart in pairs:
        within = closest + np.hypot(radial_side, toroidal_side) + slack_of(first, second)
        near = np.flatnonzero(apart.min(axis=1) < within)
        if near.size == 0:
            continue
        normal, binormal = turned_frame(first, near, degrees)
        offset = (
            radial_side * fractions[None, :, :1] * normal[:, None, :]
            + toroidal_side * fractions[None, :, 1:] * binormal[:, None, :]
        )
        position = (first.points[near][:, None, :] + offset).reshape(-1, 3)
        close = np.flatnonzero(apart[near].min(axis=0) < within)
        window = np.unique(
            (COARSE_STEP * close[:, None] + np.arange(-COARSE_STEP, COARSE_STEP + 1))
            % second.points.shape[0]
        )
        sides = (radial_side, toroidal_side)
        smallest = min(smallest, gap_to_boxes(position, second, window, sides, degrees))
    return smallest


def gap_to_boxes(
    position: FloatArray,
    line: Line,
    window: IndexArray,
    sides: tuple[float, float],
    degrees: float,
) -> float:
    """Find the smallest gap from places to the boxes about some points of one coil.

    Parameters
    ----------
    position : FloatArray
        The places, in m, of shape ``(Q, 3)``.
    line : Line
        The coil, of `centre_lines`.
    window : IndexArray
        Indices of the points of the coil whose boxes are taken.
    sides : tuple[float, float]
        Sides of a box along the normal and along the binormal, in m.
    degrees : float
        Angle by which every box is turned about its centre line, in degrees.

    Returns
    -------
    float
        The smallest gap, in m: the distance to a box from outside, and minus the depth
        below its nearest side from inside, fading beyond its ends.
    """
    centre, tangent = line.points[window], line.tangent[window]
    curvature, spacing = line.curvature[window], line.spacing[window]
    normal, binormal = turned_frame(line, window, degrees)
    half_length = (
        0.5
        * spacing
        * (
            1.0
            + 0.5 * sides[0] * np.abs(np.sum(curvature * normal, axis=1))
            + 0.5 * sides[1] * np.abs(np.sum(curvature * binormal, axis=1))
        )
    )
    smallest = np.inf
    for start in range(0, position.shape[0], BATCH):
        some = position[start : start + BATCH]
        beyond_the_end = np.maximum(
            np.abs(some @ tangent.T - np.sum(centre * tangent, axis=1)) - half_length, 0.0
        )
        beyond_the_normal_side = (
            np.abs(some @ normal.T - np.sum(centre * normal, axis=1)) - 0.5 * sides[0]
        )
        beyond_the_binormal_side = (
            np.abs(some @ binormal.T - np.sum(centre * binormal, axis=1)) - 0.5 * sides[1]
        )
        outside = np.sqrt(
            np.maximum(beyond_the_normal_side, 0.0) ** 2
            + np.maximum(beyond_the_binormal_side, 0.0) ** 2
            + beyond_the_end**2
        )
        depth = np.minimum(np.maximum(beyond_the_normal_side, beyond_the_binormal_side), 0.0)
        gaps = outside + depth * np.maximum(1.0 - beyond_the_end / half_length, 0.0)
        smallest = min(smallest, float(gaps.min()))
    return smallest


def centre_line_distance(lines: list[Line]) -> float:
    """Find the smallest distance between the points of two centre lines.

    Parameters
    ----------
    lines : list[Line]
        The coils of `centre_lines`.

    Returns
    -------
    float
        The smallest distance from a point of one of the first five coils to a point of
        another coil, in m.
    """
    return min(
        float(point_distances(first.points, second.points).min())
        for first in lines[: case.MODULAR_COIL_COUNT]
        for second in lines
        if second is not first
    )


def sampled_pairs() -> list[Pair]:
    """Give the coils that the sampling compares, for every box of this script.

    Returns
    -------
    list[Pair]
        The pairs of `neighbours` on the points of the sampling, for the largest box of the
        table and of the winding packs next to the design.
    """
    packs = [*NEAR_PACKS, *SAMPLED_PACKS, PACK, *TABLE_PACKS]
    largest = max(float(np.hypot(depth + COVER, width + COVER)) for depth, width in packs)
    return neighbours(centre_lines(SAMPLING_GRID[0]), largest)


def print_numbers(
    coil_grid: tuple[int, int], reference: dict[str, jax.Array], clearance: Callable[..., float]
) -> None:
    """Print the three numbers of the plant's gap on one grid, and the plant at the design.

    Parameters
    ----------
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.
    reference : dict[str, jax.Array]
        The numbers of `plant_numbers` on that grid.
    clearance : Callable[..., float]
        The function of `box_gap` on that grid.
    """
    scale = MAJOR_RADIUS / float(reference["reference_major_radius"])
    write(
        f"{coil_grid[0]} points, {coil_grid[1]} places: reference distance "
        f"{scale * float(reference['reference_coil_coil_distance']):.4f} m at the size of the "
        f"design, radial slope {float(reference['coil_coil_gap_radial_slope']):+.4f}, toroidal "
        f"slope {float(reference['coil_coil_gap_toroidal_slope']):+.4f}"
    )
    design = clearance(PACK[0] + COVER, PACK[1] + COVER)
    write(
        f"design, {PACK[0]:.2f} m by {PACK[1]:.3f} m: coil_coil_clearance of the boxes "
        f"{design:.6f} m, the plant {plant_gap(reference, *PACK) / design - 1.0:+.1e} of it from it"
    )


def print_gaps() -> None:
    """Print the comparisons of the first grid that have a tolerance."""
    coil_grid = COIL_GRIDS[0]
    reference, clearance = plant_numbers(coil_grid), box_gap(coil_grid)
    print_numbers(coil_grid, reference, clearance)
    worst = 0.0
    for depth, width in NEAR_PACKS:
        of_the_coils = clearance(depth + COVER, width + COVER)
        difference = plant_gap(reference, depth, width) - of_the_coils
        worst = max(worst, abs(difference))
        write(
            f"   {depth:.2f} m by {width:.3f} m: coils {of_the_coils:+.4f} m, plant less coils "
            f"{100.0 * difference:+.3f} cm"
        )
    write(f"the {len(NEAR_PACKS)} packs next to the design: at most {100.0 * worst:.3f} cm")

    pairs = sampled_pairs()
    worst = 0.0
    for depth, width in SAMPLED_PACKS:
        of_the_coils = clearance(depth + COVER, width + COVER)
        sampled = sampled_gap(pairs, SAMPLING_GRID[1], depth + COVER, width + COVER)
        bare = clearance(depth, width) - COVER
        worst = max(worst, abs(of_the_coils - sampled))
        write(
            f"   {depth:.2f} m by {width:.3f} m: coil_coil_clearance {of_the_coils:+.4f} m, the "
            f"sampling {sampled:+.4f} m, {100.0 * (of_the_coils - sampled):+.3f} cm apart; bare "
            f"winding packs less {COVER:.3f} m {bare:+.4f} m"
        )
    write(f"the {len(SAMPLED_PACKS)} packs of the sampling: at most {100.0 * worst:.3f} cm")


def print_table() -> None:
    """Print the plant against the coils and the sampling over the scratch table, on each grid."""
    pairs = sampled_pairs()
    distance = centre_line_distance(centre_lines(SAMPLING_GRID[0]))
    write(f"centre lines {distance:.4f} m apart on {SAMPLING_GRID[0]} points")
    sampled = {
        (depth, width): sampled_gap(pairs, SAMPLING_GRID[1], depth + COVER, width + COVER)
        for depth, width in TABLE_PACKS
    }
    for coil_grid in COIL_GRIDS:
        reference, clearance = plant_numbers(coil_grid), box_gap(coil_grid)
        print_numbers(coil_grid, reference, clearance)
        from_the_coils, from_the_sampling = [], []
        for (depth, width), sample in sampled.items():
            of_the_plant = plant_gap(reference, depth, width)
            of_the_coils = clearance(depth + COVER, width + COVER)
            from_the_coils.append(of_the_plant - of_the_coils)
            from_the_sampling.append(of_the_plant - sample)
            write(
                f"   {depth:.2f} m by {width:.3f} m: Eq. (57) {distance - width - COVER:+.4f} m, "
                f"sampling {sample:+.4f} m, coils {of_the_coils:+.4f} m, "
                f"plant {of_the_plant:+.4f} m"
            )
        for name, differences in (
            ("coil_coil_clearance", from_the_coils),
            ("the sampling", from_the_sampling),
        ):
            write(
                f"plant less {name} over the {len(differences)} packs: "
                f"{100.0 * min(differences):+.3f} cm to {100.0 * max(differences):+.3f} cm"
            )


def print_turned() -> None:
    """Print the gap of the design with every winding pack turned."""
    clearance, pairs = box_gap(COIL_GRIDS[0]), sampled_pairs()
    sides = (PACK[0] + COVER, PACK[1] + COVER)
    for degrees in ROTATIONS:
        write(
            f"turned by {degrees:+.0f} degrees: coil_coil_clearance "
            f"{clearance(*sides, degrees):+.4f} m, the sampling "
            f"{sampled_gap(pairs, SAMPLING_GRID[1], *sides, degrees):+.4f} m"
        )


MODES = {"gaps": print_gaps, "table": print_table, "turned": print_turned}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in MODES:
        raise SystemExit(f"usage: w7x_coil_spacing.py {' | '.join(MODES)}")
    MODES[sys.argv[1]]()
