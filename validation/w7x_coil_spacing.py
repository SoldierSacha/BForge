r"""The gap between the coils of Wendelstein 7-X at four times their size, and the plant's line.

Section 21.4 of ``docs/validation.md`` has the case and its tolerances. Run it from the root
of the repository::

    uv run python -W ignore validation/w7x_coil_spacing.py gaps
    uv run python -W ignore validation/w7x_coil_spacing.py table
    uv run python -W ignore validation/w7x_coil_spacing.py turned
    uv run python -W ignore validation/w7x_coil_spacing.py notebook
    uv run python -W ignore validation/w7x_coil_spacing.py finer

``gaps`` takes the three numbers of the plant's ``coil_coil_gap`` at the winding pack of the
design, on the first grid, and prints the plant against ``coil_coil_clearance`` at that winding
pack and at the eight next to it, ``coil_coil_clearance`` against a sampling of the surfaces at five
winding packs, and the clearance of the bare winding packs less their insulation and cases
beside that of the boxes. ``table`` prints, for each of the three grids, the three numbers, the
plant at the design, and the plant against ``coil_coil_clearance`` on that grid and against the
sampling over 36 winding packs, with what Eq. (57) of Lion et al. (2021) gives for each.
``turned`` prints the gap of the design with every winding pack turned about its centre line.
On the maintainer's Mac ``table`` took 4.6 GB at the most, ``gaps`` 1.7 GB and ``turned``
0.9 GB.

``notebook`` and ``finer`` are for the section of ``docs/validation.md`` with the label
``validation-notebook-coils-and-quench-limit``: the six numbers that
``examples/net_electric_power_sensitivities.ipynb`` takes from these coils, three of the peak
field and three of the gap. ``notebook`` takes them at the winding pack of issue 120, finds the
smallest plant of the notebook's section 3 with them, takes them again at the design where it
ends, and so on until the sides of the winding pack stay. It prints each pass with its
multipliers and with the peak field and the gap of the coils themselves at its design, where
`optimize_with_corrections` ends with the same numbers, and the smallest plant for other net
powers with the numbers of the first pass. Then, at the numbers
that the notebook has, it prints the optimum from random starts, the smallest plant for the net
powers of the notebook's figure, that of the largest of them from other starts, the plant with
the heating free and with copper in the place of superconductor, the HELIAS 5-B point, the
distance from the plasma to the coils, and the peak field of the coils beside the fit of
PROCESS's preset and two published values. ``finer`` makes the passes on the two finer grids.
The plant and its problem are the notebook's own: this script runs the code cells of the
notebook, and stops if a name that it takes from them is no longer there. ``notebook`` took
3.0 GB at the most and 8 to 13 minutes, and ``finer`` 5.4 GB and 28 minutes, on a machine that
had other work.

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
import json
import sys
from collections.abc import Callable, Mapping
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any, NamedTuple

import jax
import matplotlib
import numpy as np
from numpy.typing import NDArray

import bforge
from bforge.magnets import _bar_field_factor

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

# The notebook whose six numbers the modes ``notebook`` and ``finer`` take from the coils.
NOTEBOOK = (
    Path(__file__).resolve().parent.parent / "examples" / "net_electric_power_sensitivities.ipynb"
)
PEAK_FIELD_NUMBERS = ("peak_field_offset", "peak_field_slope", "peak_field_ratio_exponent")
# The passes end when neither side of the winding pack moves by more than this, in m. The
# maintainer asked for 1 cm.
SIDE_TOLERANCE = 1.0e-4
PASS_LIMIT = 10
# The net powers of the maintainer's scratch figures of 2026-12-24, in W.
SCRATCH_POWERS = (500.0e6, 750.0e6, 1000.0e6, 1250.0e6, 1500.0e6, 1750.0e6)
# Starts drawn between the limits of the variables, and the seed that draws them.
START_COUNT = 16
START_SEED = 45
# Starts from which the plant of the largest net power is found again: its optimum is not unique.
OTHER_DESIGN_COUNT = 3
MEGAWATT = 1.0e6
# Largest heating that the plant with the heating free may use, in W: what it has installed.
HEATING_LIMIT = 50.0 * MEGAWATT
# Limits of the copper fraction where copper takes the place of superconductor.
COPPER_LIMITS = (0.10, 0.48)
# The fit of the peak field in PROCESS's preset "Helias 5b", which the notebook had before.
PRESET_FIT = {
    "peak_field_offset": 0.688,
    "peak_field_slope": 0.025,
    "peak_field_ratio_exponent": 1.0,
}
# The peak field that the preset stores for its reference point, in T (section 7.3).
PRESET_PEAK_FIELD = 11.44
# HSR50a of Schauer et al., Contrib. Plasma Phys. 50, 750 (2010): the major radius in m (Table
# 1), and the turns and the current of a cable in A and the largest field at the conductor in T
# (Table 3). The radial and the toroidal side of the winding pack in m are worked out from the
# 13 by 12 turns of its Fig. 2, left, with the jacket and the insulations of Table 2 of Schauer
# et al., Fusion Eng. Des. 86, 636 (2011), as the record says at the label
# validation-notebook-peak-field-beside-published-values.
HSR50A_MAJOR_RADIUS = 22.0
HSR50A_COIL_CURRENT = 156 * 86.0e3
HSR50A_PEAK_FIELD = 12.3
HSR50A_PACK = (0.728, 0.687)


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


class Design(NamedTuple):
    """The size and the winding pack of a design, at which the coils are taken.

    Attributes
    ----------
    major_radius : float
        Major radius of the plasma, in m.
    winding_pack_width : float
        Radial side of the winding pack, in m.
    winding_pack_ratio : float
        Radial side of the winding pack over its toroidal side.
    """

    major_radius: float
    winding_pack_width: float
    winding_pack_ratio: float

    @property
    def toroidal_side(self) -> float:
        """Toroidal side of the winding pack, in m."""
        return self.winding_pack_width / self.winding_pack_ratio


def design_of(quantities: Mapping[str, Any]) -> Design:
    """Take the size and the winding pack out of the quantities of a plant.

    Parameters
    ----------
    quantities : Mapping[str, Any]
        Quantities of a plant by name, in SI units, with the three of `Design` among them.

    Returns
    -------
    Design
        Those three, as floats.
    """
    return Design(*(float(quantities[name]) for name in Design._fields))


@cache
def coils_on(coil_grid: tuple[int, int]) -> bforge.Assembly:
    """Assemble the coils on a grid, once.

    Parameters
    ----------
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.

    Returns
    -------
    bforge.Assembly
        `stellarator_coils` about the boundary, as ``validation/w7x_plant.py`` assembles it.
    """
    return case.coil_assembly(coil_grid=coil_grid)


def notebook_names() -> dict[str, Any]:
    """Run the code cells of the notebook, in their order.

    Returns
    -------
    dict[str, Any]
        Every name that the cells define. This script takes ``plant`` and ``design``, the
        plant and its inputs at the HELIAS 5-B point; ``models``, ``sized_plant``,
        ``sized_inputs``, ``variables``, ``limits`` and ``requirements``, the problem of
        section 3; ``REQUIREMENTS`` and ``steps``, the names of the requirements and the
        step of each bound in the table of the multipliers; ``optimum``,
        ``required_powers`` and ``scan``, the results of the notebook; and the six numbers
        of the coils as the notebook has them, ``COILS_AT_THE_DESIGN_POINT`` and
        ``COILS_AT_THE_SMALLEST_PLANT``. A name that is no longer there raises `KeyError`
        where it is taken.
    """
    # The cells draw two figures, which are not shown.
    matplotlib.use("Agg")
    names: dict[str, Any] = {}
    for cell in json.loads(NOTEBOOK.read_text())["cells"]:
        if cell["cell_type"] == "code":
            exec("".join(cell["source"]), names)
    return names


def toroid(reference: Mapping[str, float]) -> tuple[float, float]:
    """Give the two lengths through which the coil radii enter `peak_coil_field`.

    Parameters
    ----------
    reference : Mapping[str, float]
        A reference point of the plant: its major radius and the two radii of its coils,
        in m.

    Returns
    -------
    tuple[float, float]
        The major radius of the coils less their minor radius, and their major radius,
        each over the major radius of the plasma, dimensionless.
    """
    coil_major_radius = reference["reference_coil_major_radius"]
    coil_minor_radius = reference["reference_coil_minor_radius"]
    major_radius = reference["reference_major_radius"]
    return (coil_major_radius - coil_minor_radius) / major_radius, coil_major_radius / major_radius


def coil_numbers(
    coil_grid: tuple[int, int],
    preset: Mapping[str, float],
    design: Design,
) -> dict[str, float]:
    """Take the six numbers of the notebook from the coils, at a design.

    Parameters
    ----------
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.
    preset : Mapping[str, float]
        The reference point that the plant keeps: its major radius, the two radii of its
        coils, in m, and the ratio of the sides of its winding pack.
    design : Design
        The size and the winding pack at which the numbers are taken.

    Returns
    -------
    dict[str, float]
        The three numbers of `peak_coil_field` and the three of `coil_coil_gap`, by name.
        `coil_set_reference` gives them beside the reference point of the coils themselves,
        and they are brought to that of ``preset`` here. With ``P`` the field of the ideal
        toroid, ``R_c`` the major radius of the coils and ``h`` the field of a bar, the
        plant has the same peak field at every design where ``a_1 P`` and
        ``a_2 P R_c / h(r_ref)^q`` are kept, and the same gap where the reference distance
        over the reference major radius is.
    """
    own = {
        name: float(value)
        for name, value in bforge.coil_set_reference(
            coils_on(coil_grid), case.coil_values(), *design, CASE, INSULATION
        ).items()
    }
    (own_length, own_radius), (length, radius) = toroid(own), toroid(preset)
    exponent = own["peak_field_ratio_exponent"]
    bar = float(
        _bar_field_factor(preset["reference_winding_pack_ratio"])
        / _bar_field_factor(own["reference_winding_pack_ratio"])
    )
    size = preset["reference_major_radius"] / own["reference_major_radius"]
    return {
        "peak_field_offset": own["peak_field_offset"] * length / own_length,
        "peak_field_slope": (
            own["peak_field_slope"] * length / own_length * own_radius / radius * bar**exponent
        ),
        "peak_field_ratio_exponent": exponent,
        "reference_coil_coil_distance": size * own["reference_coil_coil_distance"],
        "coil_coil_gap_radial_slope": own["coil_coil_gap_radial_slope"],
        "coil_coil_gap_toroidal_slope": own["coil_coil_gap_toroidal_slope"],
    }


def coils_at(
    coil_grid: tuple[int, int], design: Design, coil_current: float
) -> tuple[float, float]:
    """Evaluate the coils themselves at the size, the current and the winding pack of a design.

    Parameters
    ----------
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.
    design : Design
        The size and the winding pack of the design.
    coil_current : float
        Current of a coil of the design, in A.

    Returns
    -------
    tuple[float, float]
        The peak field on the winding packs, in T, and `coil_coil_clearance` of the winding
        packs inside their insulation and their cases, in m, both at the size of the design.
        The field is that of the coils as ``validation/w7x_plant.py`` has them, times the
        ratio of the currents over that of the sizes, as `coil_set_reference` takes it.
    """
    coils, values = coils_on(coil_grid), case.coil_values()
    scale = design.major_radius / float(coils.evaluate(values)["major_radius"])

    def evaluated(radial_side: float, toroidal_side: float) -> dict[str, jax.Array]:
        """Evaluate the coils at their own size with a winding pack given at the design's."""
        pack = {
            "winding_pack_width": radial_side / scale,
            "winding_pack_ratio": radial_side / toroidal_side,
        }
        return coils.evaluate({**values, **pack})

    radial_side, toroidal_side = design.winding_pack_width, design.toroidal_side
    own_field = evaluated(radial_side, toroidal_side)["peak_coil_field"]
    own_gap = evaluated(radial_side + COVER, toroidal_side + COVER)["coil_coil_clearance"]
    return float(own_field / scale * coil_current / case.COIL_CURRENT), float(scale * own_gap)


def solve(
    names: Mapping[str, Any],
    numbers: Mapping[str, float],
    *,
    start: Mapping[str, float] | None = None,
    net_power: float | None = None,
    more_variables: Mapping[str, tuple[float, float]] | None = None,
    plant: bforge.Assembly | None = None,
) -> bforge.OptimizationResult:
    """Find the smallest plant of the notebook's section 3 with given numbers of the coils.

    Parameters
    ----------
    names : Mapping[str, Any]
        The names of `notebook_names`.
    numbers : Mapping[str, float]
        The six numbers of `coil_numbers`, which take the place of the notebook's.
    start : Mapping[str, float] | None
        A value of each variable to start from. Without it the start is the notebook's, the
        HELIAS 5-B point.
    net_power : float | None
        The least net electric power, in W, in the place of the notebook's.
    more_variables : Mapping[str, tuple[float, float]] | None
        Inputs that vary beside the notebook's variables, each with its two limits.
    plant : bforge.Assembly | None
        A plant in the place of the notebook's ``sized_plant``.

    Returns
    -------
    bforge.OptimizationResult
        The result of `optimize`, which minimizes the major radius under the nine
        requirements of the notebook.
    """
    plant = names["sized_plant"] if plant is None else plant
    variables = {**names["variables"], **(more_variables or {})}
    inputs = {**names["sized_inputs"], **numbers}
    limits = dict(names["limits"])
    if net_power is not None:
        limits["net power"] = net_power
    return bforge.optimize(
        plant,
        minimize="major_radius",
        variables=variables,
        fixed={name: inputs[name] for name in plant.inputs if name not in variables},
        start={name: inputs[name] for name in variables} if start is None else start,
        constraints=names["requirements"](limits),
    )


def scalars(result: bforge.OptimizationResult) -> dict[str, float]:
    """Give the scalar quantities of an optimum as floats.

    Parameters
    ----------
    result : bforge.OptimizationResult
        A result of `solve`.

    Returns
    -------
    dict[str, float]
        Every quantity of the plant at the optimum that is a scalar, in SI units.
    """
    return {name: float(value) for name, value in result.values.items() if np.ndim(value) == 0}


def describe(result: bforge.OptimizationResult) -> str:
    """Write an optimum as one line.

    Parameters
    ----------
    result : bforge.OptimizationResult
        A result of `solve`.

    Returns
    -------
    str
        Whether it converged, and its size, field, winding pack, shield, plasma and loads.
    """
    plant = scalars(result)
    return (
        f"{'converged' if result.converged else 'NOT CONVERGED'}, major radius "
        f"{plant['major_radius']:.4f} m, {plant['magnetic_field_strength']:.3f} T, winding pack "
        f"{plant['winding_pack_width']:.4f} m by {design_of(plant).toroidal_side:.4f} m, shield "
        f"{plant['shield_thickness']:.4f} m, {plant['core_electron_density']:.4e} m^-3, "
        f"{plant['core_electron_temperature'] / bforge.KEV:.3f} keV, peak field "
        f"{plant['peak_coil_field']:.3f} T, net {plant['net_electric_power'] / MEGAWATT:.1f} MW, "
        f"{plant['critical_current_fraction']:.3f} of the critical current, wall load "
        f"{plant['neutron_wall_load'] / MEGAWATT:.3f} MW/m^2, beta "
        f"{100.0 * plant['plasma_beta']:.2f}%"
    )


def against_the_coils(coil_grid: tuple[int, int], result: bforge.OptimizationResult) -> str:
    """Write how far the plant is from the coils themselves at an optimum.

    Parameters
    ----------
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.
    result : bforge.OptimizationResult
        A result of `solve`.

    Returns
    -------
    str
        The peak field of the coils at the design of the optimum with the plant's distance
        from it, and their gap beside the plant's.
    """
    plant = scalars(result)
    field, gap = coils_at(coil_grid, design_of(plant), plant["coil_current"])
    return (
        f"the coils have a peak field of {field:.4f} T, the plant "
        f"{100.0 * (plant['peak_coil_field'] / field - 1.0):+.3f}% from it, and a gap of "
        f"{100.0 * gap:+.3f} cm, the plant {100.0 * plant['coil_coil_gap']:+.3f} cm"
    )


def saved(names: Mapping[str, Any], result: bforge.OptimizationResult) -> str:
    """Write the multipliers of an optimum as the notebook's table has them.

    Parameters
    ----------
    names : Mapping[str, Any]
        The names of `notebook_names`.
    result : bforge.OptimizationResult
        A result of `solve`.

    Returns
    -------
    str
        For each requirement the major radius that a step of its bound saves, in cm, with
        the steps of the notebook, and whether every multiplier is unique. The step of the
        quench limit is one hundredth of the limit at this optimum, where the notebook's
        table has that of its own.
    """
    steps = list(names["steps"])
    quench = names["REQUIREMENTS"].index("quench limit")
    steps[quench] = (0.01 * scalars(result)["quench_current_density_limit"], steps[quench][1])
    parts = [
        f"{requirement} {100.0 * abs(multiplier) * step:.3f} cm per {unit}"
        for requirement, multiplier, (step, unit) in zip(
            names["REQUIREMENTS"], result.multipliers, steps, strict=True
        )
    ]
    unique = all(smallest == largest for smallest, largest in result.multiplier_ranges)
    return "; ".join(parts) + f"; every multiplier unique: {unique}"


def listed(numbers: Mapping[str, float]) -> str:
    """Write the six numbers of the coils one after the other.

    Parameters
    ----------
    numbers : Mapping[str, float]
        The numbers of `coil_numbers`.

    Returns
    -------
    str
        The name and the value of each, to six digits.
    """
    return ", ".join(f"{name} {value:.6g}" for name, value in numbers.items())


def largest_difference(written: Mapping[str, float], numbers: Mapping[str, float]) -> float:
    """Give how far the numbers that the notebook has are from those of the coils.

    Parameters
    ----------
    written : Mapping[str, float]
        The six numbers as the notebook has them.
    numbers : Mapping[str, float]
        The numbers of `coil_numbers`.

    Returns
    -------
    float
        The largest difference between the two, as a fraction of the number of the coils.
    """
    return max(abs(written[name] / numbers[name] - 1.0) for name in numbers)


def settle(
    names: Mapping[str, Any], coil_grid: tuple[int, int]
) -> tuple[list[dict[str, float]], bforge.OptimizationResult]:
    """Take the numbers at the design where the problem ends and solve again, until it stays.

    Parameters
    ----------
    names : Mapping[str, Any]
        The names of `notebook_names`.
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.

    Returns
    -------
    tuple[list[dict[str, float]], bforge.OptimizationResult]
        The numbers of each pass, and the optimum with those of the last, whose winding
        pack is within `SIDE_TOLERANCE` of the one that the numbers were taken at. The first
        pass takes the numbers at a major radius of 22 m and the winding pack of issue 120,
        and starts from the HELIAS 5-B point. Each later one starts from the optimum before
        it.
    """
    design, start, taken = Design(MAJOR_RADIUS, PACK[0], PACK[0] / PACK[1]), None, []
    for index in range(PASS_LIMIT):
        numbers = coil_numbers(coil_grid, names["design"], design)
        taken.append(numbers)
        write(
            f"pass {index}: numbers at a major radius of {design.major_radius:.4f} m and a "
            f"winding pack of {design.winding_pack_width:.4f} m by {design.toroidal_side:.4f} m: "
            f"{listed(numbers)}"
        )
        result = solve(names, numbers, start=start)
        write(f"   {describe(result)}")
        write(f"   {saved(names, result)}")
        write(f"   {against_the_coils(coil_grid, result)}")
        plant = scalars(result)
        ended = design_of(plant)
        radial_move = abs(ended.winding_pack_width - design.winding_pack_width)
        toroidal_move = abs(ended.toroidal_side - design.toroidal_side)
        write(
            f"   the sides moved by {100.0 * radial_move:.3f} cm and {100.0 * toroidal_move:.3f} "
            "cm, the major radius by "
            f"{100.0 * abs(ended.major_radius - design.major_radius):.3f} cm"
        )
        if max(radial_move, toroidal_move) <= SIDE_TOLERANCE:
            return taken, result
        design, start = ended, {name: plant[name] for name in names["variables"]}
    raise SystemExit(f"the winding pack did not settle in {PASS_LIMIT} passes")


def print_library_loop(
    names: Mapping[str, Any], coil_grid: tuple[int, int], result: bforge.OptimizationResult
) -> None:
    """Print where `optimize_with_corrections` ends, with the numbers taken at each design.

    Parameters
    ----------
    names : Mapping[str, Any]
        The names of `notebook_names`.
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.
    result : bforge.OptimizationResult
        The optimum of the last pass of `settle`, which the loop of the library is set
        beside. That loop starts from the HELIAS 5-B point and takes its first numbers at the
        winding pack of that point, where `settle` takes them at that of issue 120.
    """
    plant, variables, inputs = names["sized_plant"], names["variables"], names["sized_inputs"]

    def corrections(design: Mapping[str, Any]) -> dict[str, float]:
        """Take the six numbers at a design."""
        return coil_numbers(coil_grid, names["design"], design_of(design))

    looped = bforge.optimize_with_corrections(
        plant,
        "major_radius",
        variables,
        corrections=corrections,
        fixed={name: inputs[name] for name in plant.inputs if name not in variables},
        constraints=names["requirements"](names["limits"]),
        start={name: inputs[name] for name in variables},
    )
    difference = scalars(looped)["major_radius"] - scalars(result)["major_radius"]
    write(f"optimize_with_corrections: {describe(looped)}")
    write(f"   {looped.message}")
    write(f"   its major radius is {difference:+.1e} m from that of the last pass")


def print_first_numbers(names: Mapping[str, Any], numbers: Mapping[str, float]) -> None:
    """Print the smallest plant for other net powers with the numbers of the first pass.

    Parameters
    ----------
    names : Mapping[str, Any]
        The names of `notebook_names`.
    numbers : Mapping[str, float]
        The numbers of the first pass of `settle`: those of issue 120 and of section 21.4,
        with which the maintainer's scratch figures of 2026-12-24 were taken.
    """
    for power in SCRATCH_POWERS:
        result = solve(names, numbers, net_power=power)
        plant = scalars(result)
        write(
            f"with the numbers of the first pass, at least {power / MEGAWATT:.0f} MW: "
            f"{'converged' if result.converged else 'NOT CONVERGED'}, major radius "
            f"{plant['major_radius']:.4f} m, net {plant['net_electric_power'] / MEGAWATT:.1f} MW"
        )
        write(f"   {saved(names, result)}")


def print_written_numbers(
    names: Mapping[str, Any], numbers: Mapping[str, float], result: bforge.OptimizationResult
) -> None:
    """Print how far the numbers that the notebook has are from those of the last pass.

    Parameters
    ----------
    names : Mapping[str, Any]
        The names of `notebook_names`.
    numbers : Mapping[str, float]
        The numbers of the last pass of `settle`.
    result : bforge.OptimizationResult
        The optimum of that pass.
    """
    written = names["COILS_AT_THE_SMALLEST_PLANT"]
    write(
        "the notebook has "
        + ", ".join(f"{name} {value}" for name, value in written.items())
        + f": at most {largest_difference(written, numbers):.1e} of a number from the last pass"
    )
    write(f"with them, as the notebook finds it: {describe(names['optimum'])}")
    difference = scalars(names["optimum"])["major_radius"] - scalars(result)["major_radius"]
    write(f"   its major radius is {difference:+.1e} m from that of the last pass")
    write(f"   {saved(names, names['optimum'])}")


def random_start(
    generator: np.random.Generator, variables: Mapping[str, tuple[float, float]]
) -> dict[str, float]:
    """Draw a value of each variable between its limits.

    Parameters
    ----------
    generator : np.random.Generator
        The generator to draw from, which moves on by one draw for each variable.
    variables : Mapping[str, tuple[float, float]]
        The two limits of each variable.

    Returns
    -------
    dict[str, float]
        The value of each variable, in its own unit.
    """
    return {name: float(generator.uniform(*limits)) for name, limits in variables.items()}


def print_starts(names: Mapping[str, Any]) -> None:
    """Print the smallest plant from starts drawn between the limits of the variables.

    Parameters
    ----------
    names : Mapping[str, Any]
        The names of `notebook_names`.
    """
    generator = np.random.default_rng(START_SEED)
    numbers, variables = names["COILS_AT_THE_SMALLEST_PLANT"], names["variables"]
    found = [
        solve(names, numbers, start=random_start(generator, variables)) for _ in range(START_COUNT)
    ]
    radii = [scalars(result)["major_radius"] for result in found]
    reference = scalars(names["optimum"])
    furthest = max(
        abs(scalars(result)[name] - reference[name]) / (limits[1] - limits[0])
        for result in found
        for name, limits in variables.items()
    )
    write(
        f"{sum(bool(result.converged) for result in found)} of {START_COUNT} random starts "
        f"converged: major radii from {min(radii):.6f} m to {max(radii):.6f} m, and every "
        f"variable within {furthest:.1e} of the distance between its limits of the notebook's "
        "optimum"
    )


def print_powers(names: Mapping[str, Any], coil_grid: tuple[int, int]) -> None:
    """Print the smallest plant of the notebook for each net power that its figure has.

    Parameters
    ----------
    names : Mapping[str, Any]
        The names of `notebook_names`.
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.
    """
    room, wall_load = (
        names["REQUIREMENTS"].index(name)
        for name in ("room for the radial build", "peak neutron wall load")
    )
    for power, result in zip(names["required_powers"], names["scan"], strict=True):
        plant = scalars(result)
        write(
            f"at least {power / MEGAWATT:.0f} MW: major radius {plant['major_radius']:.4f} m, net "
            f"{plant['net_electric_power'] / MEGAWATT:.1f} MW, winding pack "
            f"{plant['winding_pack_width']:.3f} m by {design_of(plant).toroidal_side:.3f} m; "
            f"{100.0 * abs(result.multipliers[room]) * 0.01:.3f} cm per cm of room, "
            f"{100.0 * abs(result.multipliers[wall_load]) * 0.1 * MEGAWATT:.3f} cm per 0.1 MW/m^2 "
            f"of wall load; {against_the_coils(coil_grid, result)}"
        )


def print_other_designs(names: Mapping[str, Any]) -> None:
    """Print the smallest plant for the largest net power of the notebook from other starts.

    Parameters
    ----------
    names : Mapping[str, Any]
        The names of `notebook_names`.
    """
    generator = np.random.default_rng(START_SEED)
    numbers, variables = names["COILS_AT_THE_SMALLEST_PLANT"], names["variables"]
    power = names["required_powers"][-1]
    for _ in range(OTHER_DESIGN_COUNT):
        start = random_start(generator, variables)
        result = solve(names, numbers, start=start, net_power=power)
        write(f"at least {power / MEGAWATT:.0f} MW from a random start: {describe(result)}")


def print_variants(names: Mapping[str, Any], coil_grid: tuple[int, int]) -> None:
    """Print the smallest plant with the heating free, and with copper for superconductor.

    Parameters
    ----------
    names : Mapping[str, Any]
        The names of `notebook_names`.
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.
    """
    numbers, inputs = names["COILS_AT_THE_SMALLEST_PLANT"], names["sized_inputs"]
    conductor = inputs["copper_fraction"] + inputs["superconductor_fraction"]

    def superconductor_fraction(copper_fraction: jax.Array) -> jax.Array:
        """Give the superconductor that is left where copper takes its place."""
        return conductor - copper_fraction

    traded = bforge.stellarator_plant(
        {**names["models"], "superconductor_fraction": superconductor_fraction}
    )
    for label, result in (
        (
            f"heating free up to {HEATING_LIMIT / MEGAWATT:.0f} MW",
            solve(names, numbers, more_variables={"auxiliary_heating_power": (0.0, HEATING_LIMIT)}),
        ),
        (
            f"copper and superconductor share {conductor:.3f} of the winding pack",
            solve(names, numbers, more_variables={"copper_fraction": COPPER_LIMITS}, plant=traded),
        ),
    ):
        plant = scalars(result)
        write(
            f"{label}: {describe(result)}, heating "
            f"{plant['auxiliary_heating_power'] / MEGAWATT:.1f} MW, copper "
            f"{plant['copper_fraction']:.3f}, superconductor {plant['superconductor_fraction']:.3f}"
        )
        write(f"   {against_the_coils(coil_grid, result)}")


def print_design_point(names: Mapping[str, Any], coil_grid: tuple[int, int]) -> None:
    """Print the HELIAS 5-B point with three sets of numbers of the coils.

    Parameters
    ----------
    names : Mapping[str, Any]
        The names of `notebook_names`.
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.
    """
    inputs, written = names["design"], names["COILS_AT_THE_DESIGN_POINT"]
    design = design_of(inputs)
    numbers = coil_numbers(coil_grid, inputs, design)
    write(
        f"HELIAS 5-B point, numbers at its own winding pack: {listed(numbers)}; the notebook has "
        f"them within {largest_difference(written, numbers):.1e} of a number"
    )
    for label, changed in (
        ("the numbers of its own winding pack, as the notebook has them", written),
        ("the numbers of the smallest plant", names["COILS_AT_THE_SMALLEST_PLANT"]),
        ("the fit of PROCESS's preset", PRESET_FIT),
    ):
        plant = names["plant"].evaluate({**inputs, **changed})
        current_density = plant["superconductor_current_density"]
        write(
            f"   with {label}: peak field {float(plant['peak_coil_field']):.3f} T, "
            f"{float(current_density / plant['critical_current_density']):.3f} of the critical "
            f"current, {float(current_density / plant['quench_current_density_limit']):.3f} times "
            f"the quench limit, gap {float(plant['coil_coil_gap']):.4f} m"
        )
    field, gap = coils_at(coil_grid, design, float(plant["coil_current"]))
    write(f"   the coils themselves: peak field {field:.3f} T, gap {gap:.4f} m")


def print_peak_fields(names: Mapping[str, Any], coil_grid: tuple[int, int]) -> None:
    """Print the peak field of the coils beside the fit of the preset and published values.

    Parameters
    ----------
    names : Mapping[str, Any]
        The names of `notebook_names`.
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.
    """
    inputs = names["design"]
    point = names["plant"].evaluate(inputs)
    for label, design, coil_current, known in (
        (
            "the reference point of the preset",
            Design(
                inputs["reference_major_radius"],
                inputs["reference_winding_pack_width"],
                inputs["reference_winding_pack_ratio"],
            ),
            inputs["reference_coil_current"],
            f"{PRESET_PEAK_FIELD} T stored by the preset",
        ),
        (
            "HSR50a",
            Design(HSR50A_MAJOR_RADIUS, HSR50A_PACK[0], HSR50A_PACK[0] / HSR50A_PACK[1]),
            HSR50A_COIL_CURRENT,
            f"{HSR50A_PEAK_FIELD} T published",
        ),
        (
            "the HELIAS 5-B point of the notebook",
            design_of(inputs),
            float(point["coil_current"]),
            "none",
        ),
    ):
        of_the_coils, _ = coils_at(coil_grid, design, coil_current)
        of_the_fit = float(
            bforge.peak_coil_field(
                coil_current,
                inputs["coil_count"],
                *design,
                inputs["reference_major_radius"],
                inputs["reference_coil_major_radius"],
                inputs["reference_coil_minor_radius"],
                inputs["reference_winding_pack_ratio"],
                *(PRESET_FIT[name] for name in PEAK_FIELD_NUMBERS),
            )
        )
        write(
            f"{label}, {coil_current / 1.0e6:.3f} MA at {design.major_radius:.1f} m in a "
            f"winding pack of {design.winding_pack_width:.3f} m by {design.toroidal_side:.3f} m: "
            f"the coils {of_the_coils:.3f} T, the fit of the preset {of_the_fit:.3f} T "
            f"({100.0 * (of_the_fit / of_the_coils - 1.0):+.1f}%), "
            f"stored or published: {known}"
        )


def print_room(names: Mapping[str, Any], coil_grid: tuple[int, int]) -> None:
    """Print the distance from the plasma to the coils, of the plant and of the coils of W7-X.

    Parameters
    ----------
    names : Mapping[str, Any]
        The names of `notebook_names`.
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.
    """
    design = names["design"]
    of_the_plant = float(names["plant"].evaluate(design)["coil_plasma_distance"])
    coils = coils_on(coil_grid).evaluate(case.coil_values())
    scale = design["major_radius"] / float(coils["major_radius"])
    write(
        f"from the plasma to the centre line of a coil at a major radius of "
        f"{design['major_radius']:.1f} m: the plant, with the numbers of the preset, "
        f"{of_the_plant:.3f} m about a plasma with a minor radius of {design['minor_radius']:.3f} "
        f"m; the coils of W7-X at {scale:.3f} times their size "
        f"{scale * float(coils['coil_plasma_distance']):.3f} m about their own boundary, with a "
        f"minor radius of {scale * float(coils['minor_radius']):.3f} m"
    )


def print_notebook() -> None:
    """Print the passes on the first grid, and the notebook's results at the numbers it has."""
    names, coil_grid = notebook_names(), COIL_GRIDS[0]
    taken, result = settle(names, coil_grid)
    print_library_loop(names, coil_grid, result)
    print_first_numbers(names, taken[0])
    print_written_numbers(names, taken[-1], result)
    print_starts(names)
    print_powers(names, coil_grid)
    print_other_designs(names)
    print_variants(names, coil_grid)
    print_design_point(names, coil_grid)
    print_room(names, coil_grid)
    print_peak_fields(names, coil_grid)


def print_finer() -> None:
    """Print the passes on the two finer grids."""
    names = notebook_names()
    for coil_grid in COIL_GRIDS[1:]:
        write(f"{coil_grid[0]} points, {coil_grid[1]} places:")
        _, result = settle(names, coil_grid)
        difference = scalars(result)["major_radius"] - scalars(names["optimum"])["major_radius"]
        write(f"   its major radius is {100.0 * difference:+.3f} cm from the notebook's")


MODES = {
    "gaps": print_gaps,
    "table": print_table,
    "turned": print_turned,
    "notebook": print_notebook,
    "finer": print_finer,
}

if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in MODES:
        raise SystemExit(f"usage: w7x_coil_spacing.py {' | '.join(MODES)}")
    MODES[sys.argv[1]]()
