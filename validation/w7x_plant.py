r"""Evaluate ``bforge`` on the modular coils of Wendelstein 7-X, and a plant around them.

Section 20.4 of ``docs/validation.md`` has the case and its tolerances. Run it from the root
of the repository::

    uv run python -W ignore validation/w7x_plant.py numbers
    uv run python -W ignore validation/w7x_plant.py forms
    uv run python -W ignore validation/w7x_plant.py grids
    uv run python -W ignore validation/w7x_plant.py limit
    uv run python -W ignore validation/w7x_plant.py loop
    uv run python -W ignore validation/w7x_plant.py direct
    uv run python -W ignore validation/w7x_plant.py optima
    uv run python -W ignore validation/w7x_plant.py packs
    uv run python -W ignore validation/w7x_plant.py switch
    uv run python -W ignore validation/w7x_plant.py slopes

``numbers`` finds the magnetic axis of the coils and prints its distance from the axis in the
input of VMEC, its residue, the stored energy and the current at 3 T, and the sizes, the loads
and the distances of the coils beside those of PROCESS's preset ``W7X50``. ``forms`` takes the
numbers of the plant at one winding pack and compares the plant's peak field, force and
inductance with those of the coils at other widths and at other ratios of its sides, and says
where on the coils the largest force is at each width and what the plant misses at the place
that it follows. ``grids`` makes that comparison again with more points on a coil and more
places on a side, and says which coil bears the most at the optimum of the loop and about it
on each of those grids. It takes about 25 minutes, and needs ``loop`` first. ``limit`` makes
the comparison of the peak field with the largest field itself, which no grid samples: from the
largest values of a grid it moves the place along the coil and along the side to where the field
is largest, at the winding pack of the calibration and at the others, with two numbers of points
for the integrals along the coils. It first checks on the grid of this case that the form of the
plant that it writes out gives the plant. It takes about three minutes. ``loop`` finds
the cheapest plant around the coils with ``optimize_with_corrections``, prints the gap between
neighbouring winding packs at that optimum (section 20.5) and keeps the design in
``output/w7x_plant/``.
``direct`` finds the same optimum with ``optimize`` and the results of the coils in the
plant, and prints how far apart the two are. It takes about 17 minutes, and needs ``loop`` first.
``optima`` prints the gap at the other optima of the loop, those of section 20.3 on coils that
are made up. Both say which coil bears the largest force and which has the largest field, how
far below the next coil is, and at which other width another coil or another place leads
(section 20.6). ``packs`` compares the plant with the two sets of eighteen coils of section 20.2
at the eight other winding packs of that section, and the plant's gap between neighbouring coils
with theirs (section 21.3). ``switch`` runs the loop on two problems whose
optimum is at the width where the largest force moves from one coil of W7-X to another (section
20.6). ``slopes`` prints the numbers of the gap between the two loops of section 21.2 at three
smoothing lengths.

The coils are read from ``.reference/papers/simsopt_2026_w7x_coils.dat`` and the boundary and
the axis from ``.reference/papers/simsopt_2026_w7x_boundary_input.txt``, which
``validation/papers.md`` lists. Neither is committed. The plant, its models and the two ways
to its optimum are those of ``tests/test_fidelity.py``, which this script loads by its path.
It is no test: it imports ``bforge``.
"""

import hashlib
import importlib.util
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq, minimize

import bforge
from bforge._axis import magnetic_axis
from bforge._smooth import smooth_maximum
from bforge.coil_set import (
    _first_coils_field_strength,
    _first_coils_force_per_length,
    _other_coils_magnetic_field,
)
from bforge.magnets import _bar_field_factor
from bforge.surface import _average_radii
from bforge.winding_pack import (
    _conductor_magnetic_field,
    _regularization_length,
    _surface_places,
)

FloatArray = NDArray[np.float64]

REPOSITORY = Path(__file__).resolve().parent.parent
PAPERS = REPOSITORY / ".reference" / "papers"
COILS_FILE = PAPERS / "simsopt_2026_w7x_coils.dat"
BOUNDARY_FILE = PAPERS / "simsopt_2026_w7x_boundary_input.txt"
SHA_256 = {
    COILS_FILE: "7c17c0c589026915414676fe47c10cd0aefa581c23dccbb390b08f8b73580de6",
    BOUNDARY_FILE: "b438c6cc9c759116d4732bec7eff43c4bec62769e0f7f39a1d71f39784fa7e30",
}
DESIGN_FILE = REPOSITORY / "output" / "w7x_plant" / "design_of_the_loop.npz"

FIELD_PERIODS = 5
MODULAR_COIL_COUNT = 5
POINT_COUNT = 128
SIDE_POINT_COUNT = 9
BOUNDARY_GRID = (32, 16)
# Points on a coil and places on a side: the grid of section 20.4, and finer ones.
COIL_GRIDS = ((POINT_COUNT, SIDE_POINT_COUNT), (128, 17), (256, 17), (256, 33), (512, 17))
# Points on a coil for the integrals along it in ``limit``, which samples no place.
LIMIT_POINT_COUNTS = (256, 512)
# The grid on which ``limit`` looks for the places to start from.
SCAN_GRID = (256, 17)
# A local largest field of that grid within this fraction of the largest is a start.
START_SPREAD = 0.02
# Finer grids, for how the distance to the plasma and its slope depend on the points.
FINER_GRIDS = ((64, 33), (128, 65))
COIL_CURRENT = 1.62e6
PACK_WIDTH = 0.18
PACK_RATIO = 0.18 / 0.15
# The case and the insulation around that winding pack, in m, for the numbers of the gap
# between coils. Nothing that this script prints of W7-X depends on them.
PACK_COVER = (0.06, 0.018)
FIELD_AT_FULL_POWER = 3.0
# P. Védrine, CERN-2014-005, p. 580.
PUBLISHED_ENERGY = 600.0e6
# What PROCESS stores for ``W7X50`` at its reference point, in
# ``process/models/stellarator/preset_config.py``: at 3 T, with the plasma at 5.5 m.
PRESET: dict[str, float] = {
    "major_radius": 5.5,
    "minor_radius": 0.49,
    "plasma_surface_area": 128.3,
    "coil_major_radius": 5.62,
    "coil_minor_radius": 1.18,
    "coil_current": 1.745e6,
    "coil_set_inductance": 412.4e-6,
    "peak_coil_field": 6.3,
    # The largest force per volume of winding pack times the area of the winding pack.
    "peak_force_per_length": 250.0e6 * 0.18 * 0.15,
    "coil_plasma_distance": 0.39,
    "coil_plasma_distance_slope": -1.0,
    "bend_radius": 0.39,
}
WIDTH_FACTORS = (0.5, 0.7, 1.4, 1.8)
COMPARED = ("peak_coil_field", "peak_force_per_length", "coil_set_inductance")
# More widths, for the range over which one calibration holds.
MORE_WIDTH_FACTORS = (0.6, 0.8, 0.9, 1.1, 1.2, 1.3, 1.35, 1.5, 1.6)
# Ratios of the sides about that of the calibration, reported only.
OTHER_RATIOS = (0.5, 0.6, 0.8, 1.0, 1.2, 1.5, 1.8, 2.4)
# Widths over that of the calibration and ratios of the sides that ``grids`` compares.
SAMPLED_PACKS = (
    *((factor, PACK_RATIO) for factor in (0.5, 0.7, 1.35, 1.4, 1.8)),
    *((1.0, ratio) for ratio in (0.6, 2.4)),
)
# Widths over that of the optimum of the loop at which ``grids`` says which coil leads.
SAMPLED_FACTORS = (0.5, 0.75, 0.9, 0.94, 0.96, 0.98, 1.0, 1.25, 1.5, 1.6, 1.95, 2.0)
# Where another coil or place leads is looked for in steps of this factor of the width, from
# the width of an optimum to a half and to twice of it.
WIDTH_STEP = 0.01
WIDTH_RANGE = (0.5, 2.0)
# A largest value that moves by more points than this in one step has gone to another place.
DRIFT_POINT_COUNT = 5


@dataclass(frozen=True)
class CoilCase:
    """Coils around which the loop has found an optimum, and their grids."""

    name: str
    """What the coils are."""
    assembly: bforge.Assembly
    """The coils, as `stellarator_coils` assembles them."""
    values: dict[str, ArrayLike]
    """Their inputs, in SI units. The sides of the winding pack are not read."""
    field_period_count: int
    """Number of field periods."""
    point_count: int
    """Number of points on each coil."""
    side_point_count: int
    """Number of places on each side of a cross-section."""


def write(line: str) -> None:
    """Write one line to the standard output at once.

    Parameters
    ----------
    line : str
        The line, without its end.
    """
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def fidelity_tests() -> ModuleType:
    """Import ``tests/test_fidelity.py``, which is in no package.

    Returns
    -------
    ModuleType
        The module, with the plant of section 20.3 and the two ways to its optimum.
    """
    specification = importlib.util.spec_from_file_location(
        "test_fidelity", REPOSITORY / "tests" / "test_fidelity.py"
    )
    if specification is None or specification.loader is None:
        raise ImportError("tests/test_fidelity.py cannot be loaded")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def checked_text(path: Path) -> str:
    """Read a file of ``.reference/papers/`` if it is the one that was read before.

    Parameters
    ----------
    path : Path
        The file.

    Returns
    -------
    str
        Its text.
    """
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != SHA_256[path]:
        raise ValueError(f"{path.name} is not the file that validation/papers.md lists")
    return content.decode()


def modular_coils() -> FloatArray:
    """Read the five modular coils of half a field period.

    Returns
    -------
    FloatArray
        Their Fourier coefficients, in m, of shape ``(5, 97, 3)``. The file has a row for
        each order from 0 to 48 and, for each coil, the sine and the cosine coefficient of
        each coordinate. The two planar coils after these five are left out.
    """
    rows = np.array(
        [
            [float(entry) for entry in line.split(",")]
            for line in checked_text(COILS_FILE).split("\n")
            if line.strip()
        ]
    )
    table = rows.reshape(rows.shape[0], -1, 3, 2)[:, :MODULAR_COIL_COUNT]
    sine_then_cosine = np.moveaxis(table, 3, 1).reshape(-1, MODULAR_COIL_COUNT, 3)
    # The sine of the order 0, which is zero, is no row of `coil_set_coefficients`.
    return np.moveaxis(sine_then_cosine[1:], 1, 0)


def boundary() -> FloatArray:
    """Read the boundary of the plasma.

    Returns
    -------
    FloatArray
        Its Fourier coefficients as `surface_position` takes them, in m.
    """
    entry = re.compile(
        r"RBC\(\s*(-?\d+),\s*(-?\d+)\)\s*=\s*(\S+?),\s*ZBS\(\s*-?\d+,\s*-?\d+\)\s*=\s*(\S+)"
    )
    terms = [
        (int(toroidal), int(poloidal), float(radius), float(height))
        for toroidal, poloidal, radius, height in entry.findall(checked_text(BOUNDARY_FILE))
    ]
    highest_poloidal = max(poloidal for _, poloidal, _, _ in terms)
    highest_toroidal = max(abs(toroidal) for toroidal, _, _, _ in terms)
    coefficients = np.zeros((highest_poloidal + 1, 2 * highest_toroidal + 1, 2))
    for toroidal, poloidal, radius, height in terms:
        coefficients[poloidal, toroidal + highest_toroidal] = [radius, height]
    return coefficients


def axis_of_vmec(toroidal_angle: FloatArray) -> FloatArray:
    """Evaluate the magnetic axis in the input of VMEC.

    Parameters
    ----------
    toroidal_angle : FloatArray
        Toroidal angles, in rad, of shape ``(K,)``.

    Returns
    -------
    FloatArray
        The distance from the ``z`` axis and the height at each angle, in m, of shape
        ``(K, 2)``. The place of a coefficient in its list is its order, and the sines
        have the sign of minus the order, as in the series of the boundary.
    """
    text = checked_text(BOUNDARY_FILE)
    lists = []
    for name in ("RAXIS_CC", "ZAXIS_CS"):
        line = re.search(rf"{name}\s*=\s*(.+)", text)
        if line is None:
            raise ValueError(f"{BOUNDARY_FILE.name} has no {name}")
        lists.append(np.array([float(entry) for entry in line.group(1).split()]))
    phase = [np.outer(toroidal_angle, FIELD_PERIODS * np.arange(series.size)) for series in lists]
    return np.stack([np.cos(phase[0]) @ lists[0], -np.sin(phase[1]) @ lists[1]], axis=1)


def coil_assembly(
    boundary_grid: tuple[int, int] = BOUNDARY_GRID, coil_grid: tuple[int, int] = COIL_GRIDS[0]
) -> bforge.Assembly:
    """Assemble the coils about the boundary.

    Parameters
    ----------
    boundary_grid : tuple[int, int]
        Numbers of poloidal and of toroidal angles of the points of the boundary.
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.

    Returns
    -------
    bforge.Assembly
        `stellarator_coils` on those grids, without them on those of section 20.4.
    """
    return bforge.stellarator_coils(FIELD_PERIODS, *coil_grid, boundary(), *boundary_grid)


def coil_values() -> dict[str, ArrayLike]:
    """Give every input of the coils.

    Returns
    -------
    dict[str, ArrayLike]
        The inputs of section 20.4, in SI units. The width of the tape and the scale of its
        strain enter no quantity that this script prints.
    """
    return {
        "coil_set_coefficients": modular_coils(),
        "coil_currents": np.full(MODULAR_COIL_COUNT, COIL_CURRENT),
        "winding_pack_width": PACK_WIDTH,
        "winding_pack_ratio": PACK_RATIO,
        "winding_pack_rotation": 0.0,
        "tape_width": 0.004,
        "smoothing_length": 1.0e-4,
        "smoothing_force_per_length": 100.0,
        "smoothing_field_strength": 1.0e-4,
        "smoothing_strain": 1.0e-6,
    }


def print_axis() -> None:
    """Print how far the axis of the coils is from that of VMEC, and the field along it."""
    values = coil_values()
    coils = bforge.symmetric_coil_set(values["coil_set_coefficients"], FIELD_PERIODS)
    currents = bforge.symmetric_coil_currents(values["coil_currents"], FIELD_PERIODS)
    centre_line = jnp.asarray(np.sum(boundary()[:1], axis=0))
    _, minor_radius = _average_radii(boundary(), FIELD_PERIODS)
    position, line_element, residue = magnetic_axis(
        coils, POINT_COUNT, currents, FIELD_PERIODS, centre_line, minor_radius
    )
    points = np.asarray(position)
    distance = np.hypot(points[:, 0], points[:, 1])
    line = np.stack([distance, points[:, 2]], axis=1)
    toroidal_angle = np.arctan2(points[:, 1], points[:, 0])
    gap = np.linalg.norm(line - axis_of_vmec(toroidal_angle), axis=1)
    write(
        f"axis: at {gap.size} angles of half a field period the largest distance from that of "
        f"VMEC is {1e3 * np.max(gap):.4f} mm, the mean {1e3 * np.mean(gap):.4f} mm; tolerance 5 mm"
    )
    transform = FIELD_PERIODS / np.pi * np.arcsin(np.sqrt(float(residue)))
    write(f"residue {float(residue):.6f}, a rotational transform of {transform:.4f} on the axis")

    field = np.asarray(bforge.curve_set_magnetic_field(coils, POINT_COUNT, currents, position))
    weight = np.linalg.norm(np.asarray(line_element), axis=1)
    around = np.stack([-points[:, 1], points[:, 0]], axis=1) / distance[:, None]
    strength = np.sum(np.linalg.norm(field, axis=1) * weight) / np.sum(weight)
    toroidal = abs(np.sum(np.sum(field[:, :2] * around, axis=1) * weight)) / np.sum(weight)
    write(
        f"field along the axis at {COIL_CURRENT / 1e6:.2f} MA: mean strength {strength:.6f} T, "
        f"mean toroidal component {toroidal:.6f} T, {toroidal / strength - 1.0:+.3%} from it"
    )


def print_numbers() -> None:
    """Print the axis, the energy and the current at 3 T and the preset of PROCESS."""
    print_axis()
    quantities = {
        name: float(value)
        for name, value in coil_assembly().evaluate(coil_values()).items()
        if jnp.ndim(value) == 0
    }
    current_ratio = FIELD_AT_FULL_POWER / quantities["magnetic_field_strength"]
    energy = quantities["stored_magnetic_energy"] * current_ratio**2
    current = quantities["coil_current"] * current_ratio
    write(
        f"at 3 T: stored energy {energy / 1e6:.2f} MJ against {PUBLISHED_ENERGY / 1e6:.0f} MJ, "
        f"{(energy - PUBLISHED_ENERGY) / 1e6:+.2f} MJ; tolerance 50 MJ"
    )
    write(
        f"at 3 T: current of a coil {current / 1e6:.5f} MA against "
        f"{PRESET['coil_current'] / 1e6:.3f} MA, {current / PRESET['coil_current'] - 1.0:+.3%}; "
        "tolerance 1%"
    )
    at_full_field = {
        **quantities,
        "coil_current": current,
        "peak_coil_field": quantities["peak_coil_field"] * current_ratio,
        "peak_force_per_length": quantities["peak_force_per_length"] * current_ratio**2,
    }
    write("at 3 T, beside the preset W7X50 of PROCESS, in SI units, reported only:")
    for name, preset in PRESET.items():
        write(f"  {name:28s} {at_full_field[name]:12.6g} {preset:12.6g}")
    for name in ("coil_coil_distance", "coil_coil_clearance", "coil_plasma_clearance"):
        write(f"  {name:28s} {at_full_field[name]:12.6g}")
    for grid in (BOUNDARY_GRID, *FINER_GRIDS):
        finer = coil_assembly(grid).evaluate(coil_values())
        write(
            f"{grid[0]} by {grid[1]} points of the boundary: distance from the plasma to a coil "
            f"{float(finer['coil_plasma_distance']):.5f} m, its slope with the minor radius "
            f"{float(finer['coil_plasma_distance_slope']):.3f}"
        )


def calibrated_plant(
    coil_grid: tuple[int, int],
) -> tuple[dict[str, jax.Array], Callable[[float, float], list[float]]]:
    """Take the numbers of the plant at one winding pack, to compare it with the coils.

    Parameters
    ----------
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.

    Returns
    -------
    reference : dict[str, jax.Array]
        The inputs of the plant that `coil_set_reference` gives, in SI units.
    differences : Callable[[float, float], list[float]]
        A function of the width of a winding pack over that of the calibration and of the
        ratio of its sides. It gives the plant over the coils less 1, for each quantity of
        ``COMPARED``.
    """
    coils, values = coil_assembly(coil_grid=coil_grid), coil_values()
    tests = fidelity_tests()
    size = bforge.coil_set_reference(coils, values, 1.0, PACK_WIDTH, PACK_RATIO, *PACK_COVER)[
        "reference_major_radius"
    ]
    reference = bforge.coil_set_reference(coils, values, size, PACK_WIDTH, PACK_RATIO, *PACK_COVER)
    results = jax.jit(
        lambda width, ratio: [
            coils.evaluate({**values, "winding_pack_width": width, "winding_pack_ratio": ratio})[
                name
            ]
            for name in COMPARED
        ]
    )

    def differences(factor: float, ratio: float) -> list[float]:
        """Compare the plant with the coils at one winding pack.

        Parameters
        ----------
        factor : float
            The width of the winding pack over the width of the calibration.
        ratio : float
            The ratio of its sides, dimensionless.

        Returns
        -------
        list[float]
            The plant over the coils less 1, for each quantity compared.
        """
        width = factor * PACK_WIDTH
        design = jnp.stack(
            [
                reference["reference_magnetic_field_strength"],
                size,
                reference["reference_minor_radius"],
                jnp.asarray(width),
                jnp.asarray(ratio),
            ]
        )
        of_the_plant = tests.plant_magnets(design, reference)[1:4]
        return [
            float(plant / coil) - 1.0
            for plant, coil in zip(of_the_plant, results(width, ratio), strict=True)
        ]

    return reference, differences


def print_forms() -> None:
    """Print how far the plant is from the coils at other winding packs."""
    reference, differences = calibrated_plant(COIL_GRIDS[0])
    for name, value in reference.items():
        write(f"  {name:36s} {float(value):.8g}")
    write(f"width over {PACK_WIDTH} m, and the plant over the coils less 1: " + ", ".join(COMPARED))
    for factor in (*WIDTH_FACTORS, 1.0, *MORE_WIDTH_FACTORS):
        of_each = " ".join(f"{difference:+.3e}" for difference in differences(factor, PACK_RATIO))
        write(f"  {factor:4.2f} {of_each}")
    write("ratio of the sides at that width, the same three, and where the largest loads are")
    for ratio in OTHER_RATIOS:
        of_each = " ".join(f"{difference:+.3e}" for difference in differences(1.0, ratio))
        places = [
            f"{name} on coil {coil + 1}, point {point}"
            for name, load in loads_on_each_coil(w7x_case(), ratio).items()
            for coil, point in [leader(load(PACK_WIDTH))]
        ]
        write(f"  {ratio:4.2f} {of_each}  " + "; ".join(places))
    print_places()


def print_grids() -> None:
    """Print what more points on a coil and more places on a side change."""
    size = float(coil_assembly().evaluate(coil_values())["major_radius"])
    with np.load(DESIGN_FILE) as of_the_loop:
        optimum = float(of_the_loop["winding_pack_width"] / of_the_loop["major_radius"]) * size
    for coil_grid in COIL_GRIDS:
        write(f"{coil_grid[0]} points on a coil and {coil_grid[1]} places on a side")
        write("  width, ratio, and the plant over the coils less 1: " + ", ".join(COMPARED))
        _, differences = calibrated_plant(coil_grid)
        for factor, ratio in SAMPLED_PACKS:
            of_each = " ".join(f"{difference:+.3%}" for difference in differences(factor, ratio))
            write(f"  {factor:4.2f} {ratio:4.2f} {of_each}")
        write("  who leads, as coil@place along it, at factors of the width of the optimum")
        for name, load in loads_on_each_coil(w7x_case(coil_grid), PACK_RATIO).items():
            second, first = np.sort(np.max(load(optimum), axis=1))[-2:]
            places = [(factor, *leader(load(factor * optimum))) for factor in SAMPLED_FACTORS]
            write(
                f"  {name}: the next coil at the optimum {1.0 - second / first:.2%} lower; "
                + " ".join(
                    f"{factor:.2f}:{coil + 1}@{point / coil_grid[0]:.3f}"
                    for factor, coil, point in places
                )
            )


def moved_along(coefficients: jax.Array, coil: jax.Array, turn: jax.Array) -> jax.Array:
    """Move the points of one coil along its curve.

    Parameters
    ----------
    coefficients : jax.Array
        Fourier coefficients of the centre line of every coil, in m, of shape ``(C, M, 3)``:
        the constant, then the sine and the cosine of each order in turn.
    coil : jax.Array
        The index of the coil to move, an integer.
    turn : jax.Array
        How far to move its points, in turns of its curve parameter.

    Returns
    -------
    jax.Array
        The coefficients, with the first point of that coil where its curve parameter was
        ``turn`` turns. The curve is the same.
    """
    order = jnp.arange(1, (coefficients.shape[1] - 1) // 2 + 1)[:, None]
    angle = 2.0 * jnp.pi * turn * order
    sine, cosine = coefficients[coil, 1::2], coefficients[coil, 2::2]
    curve = (
        coefficients[coil]
        .at[1::2]
        .set(sine * jnp.cos(angle) - cosine * jnp.sin(angle))
        .at[2::2]
        .set(sine * jnp.sin(angle) + cosine * jnp.cos(angle))
    )
    return coefficients.at[coil].set(curve)


def unsampled_field(point_count: int) -> Callable[..., tuple[jax.Array, tuple[jax.Array, ...]]]:
    """Make the field strength at any place on the conductor of a coil of W7-X.

    Parameters
    ----------
    point_count : int
        Number of points on each coil for the integrals along it.

    Returns
    -------
    Callable[..., tuple[jax.Array, tuple[jax.Array, ...]]]
        A function of the coil, counted from zero, of the side, 0 to 3 in the order of the
        places of `_first_coils_field_strength`, of the place on that side, and of the width of
        the winding pack in m and its ratio. The place is the curve parameter in turns and the
        offset along the side over half its length, from -1 to 1. It gives the strength of the
        field of all the coils there in T, and its derivatives with respect to the place, the
        width and the ratio.
    """
    values = coil_values()
    coefficients = bforge.symmetric_coil_set(values["coil_set_coefficients"], FIELD_PERIODS)
    currents = bforge.symmetric_coil_currents(values["coil_currents"], FIELD_PERIODS)
    rotation = jnp.zeros(point_count)

    def strength(
        coil: jax.Array, side: jax.Array, place: jax.Array, width: jax.Array, ratio: jax.Array
    ) -> jax.Array:
        """Field strength at one place, in T."""
        moved = moved_along(coefficients, coil, place[0])
        edge = 1.0 - 2.0 * (side % 2)
        normal_fraction = jnp.where(side < 2, place[1], edge).reshape(1, 1)
        binormal_fraction = jnp.where(side < 2, edge, place[1]).reshape(1, 1)
        pack = (width, ratio, rotation)
        own_field = _conductor_magnetic_field(
            moved[coil], point_count, currents[coil], pack, normal_fraction, binormal_fraction
        )
        position = _surface_places(
            moved[coil], point_count, pack, normal_fraction, binormal_fraction
        )
        other_field = _other_coils_magnetic_field(
            moved, point_count, currents, coil[None], position[:, :1]
        )
        return jnp.linalg.norm(own_field[0, 0] + other_field[0, 0])

    return jax.jit(jax.value_and_grad(strength, argnums=(2, 3, 4)))


def sampled_field(coil_grid: tuple[int, int], width: float, ratio: float) -> FloatArray:
    """Give the field strength at the sampled places of the coils of W7-X.

    Parameters
    ----------
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.
    width : float
        The width of the winding pack, in m.
    ratio : float
        Its width over its other side, dimensionless.

    Returns
    -------
    FloatArray
        The strength in T at each place of each cross-section of the five coils given, of shape
        ``(5, 4 S, N)``, as `_first_coils_field_strength` gives it.
    """
    values = coil_values()
    point_count, side_point_count = coil_grid
    strength = _first_coils_field_strength(
        bforge.symmetric_coil_set(values["coil_set_coefficients"], FIELD_PERIODS),
        point_count,
        bforge.symmetric_coil_currents(values["coil_currents"], FIELD_PERIODS),
        (jnp.asarray(width), jnp.asarray(ratio), jnp.zeros((MODULAR_COIL_COUNT, point_count))),
        side_point_count,
    )
    return np.asarray(strength)


def search_starts(strength: FloatArray) -> list[tuple[int, int, float, float]]:
    """Find the sampled places from which to look for the largest field.

    Parameters
    ----------
    strength : FloatArray
        The field strength at the sampled places of each coil, in T, of shape ``(C, 4 S, N)``.

    Returns
    -------
    list[tuple[int, int, float, float]]
        The coil, the side, the curve parameter in turns and the offset along the side of each
        value that none of its neighbours on its side exceeds and that is within
        ``START_SPREAD`` of the largest of all.
    """
    coil_count, place_count, point_count = strength.shape
    side_point_count = place_count // 4
    on_sides = strength.reshape(coil_count, 4, side_point_count, point_count)
    padded = np.pad(on_sides, ((0, 0), (0, 0), (1, 1), (0, 0)), constant_values=-np.inf)
    is_start = (
        (on_sides >= padded[:, :, :-2])
        & (on_sides >= padded[:, :, 2:])
        & (on_sides >= np.roll(on_sides, 1, axis=3))
        & (on_sides >= np.roll(on_sides, -1, axis=3))
        & (on_sides >= (1.0 - START_SPREAD) * strength.max())
    )
    offsets = np.linspace(-1.0, 1.0, side_point_count)
    return [
        (int(coil), int(side), point / point_count, float(offsets[place]))
        for coil, side, place, point in zip(*np.nonzero(is_start), strict=True)
    ]


def climb(
    field: Callable[..., tuple[jax.Array, tuple[jax.Array, ...]]],
    start: tuple[int, int, float, float],
    pack: tuple[float, float],
) -> tuple[float, FloatArray, FloatArray]:
    """Move from one place to where the field is largest about it, by L-BFGS-B.

    Parameters
    ----------
    field : Callable[..., tuple[jax.Array, tuple[jax.Array, ...]]]
        The field strength and its derivatives, as `unsampled_field` makes them.
    start : tuple[int, int, float, float]
        The coil, the side, the curve parameter in turns and the offset along the side.
    pack : tuple[float, float]
        The width of the winding pack in m and its ratio, dimensionless.

    Returns
    -------
    strength : float
        The largest field strength found, in T.
    place : FloatArray
        Where: the curve parameter in turns and the offset along the side.
    slope : FloatArray
        The derivatives of the field there with respect to the place, in T per turn and in T,
        set to zero for an offset at the end of the side where the field rises beyond it.
    """
    coil, side, turn, offset = start
    # The curve parameter is moved in steps of the scan, to scale it as the offset.
    step = 1.0 / SCAN_GRID[0]

    def negative(scaled: FloatArray) -> tuple[float, FloatArray]:
        """Give the field strength less than zero, and its derivatives, to the optimizer."""
        place = jnp.asarray([scaled[0] * step, scaled[1]])
        strength, (slope, _, _) = field(coil, side, place, *pack)
        return -float(strength), -np.asarray(slope) * np.array([step, 1.0])

    found = minimize(
        negative,
        np.array([turn / step, offset]),
        jac=True,
        method="L-BFGS-B",
        bounds=((None, None), (-1.0, 1.0)),
        options={"ftol": 1.0e-15, "gtol": 1.0e-12, "maxiter": 1000},
    )
    place = np.array([found.x[0] * step, found.x[1]])
    slope = -np.asarray(found.jac) / np.array([step, 1.0])
    rises_beyond = (place[1] >= 1.0 and slope[1] > 0.0) or (place[1] <= -1.0 and slope[1] < 0.0)
    if rises_beyond:
        slope[1] = 0.0
    return -float(found.fun), place, slope


def largest_field(
    field: Callable[..., tuple[jax.Array, tuple[jax.Array, ...]]],
    starts: list[tuple[int, int, float, float]],
    pack: tuple[float, float],
) -> tuple[float, FloatArray, str]:
    """Find the largest field strength on the conductors, which no grid samples.

    Parameters
    ----------
    field : Callable[..., tuple[jax.Array, tuple[jax.Array, ...]]]
        The field strength and its derivatives, as `unsampled_field` makes them.
    starts : list[tuple[int, int, float, float]]
        The places to start from, as `search_starts` gives them.
    pack : tuple[float, float]
        The width of the winding pack in m and its ratio, dimensionless.

    Returns
    -------
    strength : float
        The largest field strength, in T.
    derivatives : FloatArray
        Its derivatives with respect to the width, in T/m, and to the ratio, in T.
    where : str
        The coil and the side, counted from one, the place and what is left of the slope.
    """
    climbs = [(*climb(field, start, pack), start) for start in starts]
    strength, place, slope, (coil, side, _, _) = max(climbs, key=lambda found: found[0])
    _, (_, width_slope, ratio_slope) = field(coil, side, jnp.asarray(place), *pack)
    where = (
        f"on coil {coil + 1}, side {side + 1}, at {place[0] % 1.0:.6f} of its turn and "
        f"{place[1]:+.5f} along the side, slopes left {abs(slope[0]):.0e} T per turn and "
        f"{abs(slope[1]):.0e} T, from {len(starts)} starts"
    )
    return strength, np.array([float(width_slope), float(ratio_slope)]), where


def sampled_peak(
    coil_grid: tuple[int, int], maximum: Callable[[jax.Array], jax.Array]
) -> Callable[[float, float], tuple[jax.Array, tuple[jax.Array, jax.Array]]]:
    """Make the peak field of the sampled places of the coils of W7-X, and its derivatives.

    Parameters
    ----------
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.
    maximum : Callable[[jax.Array], jax.Array]
        The maximum to take over the field strength at those places, in T.

    Returns
    -------
    Callable[[float, float], tuple[jax.Array, tuple[jax.Array, jax.Array]]]
        A function of the width of the winding pack in m and its ratio. It gives that maximum
        over the sampled places of the five coils given in T, and its derivatives with respect
        to the width, in T/m, and to the ratio, in T.
    """
    values = coil_values()
    point_count, side_point_count = coil_grid
    whole = (
        bforge.symmetric_coil_set(values["coil_set_coefficients"], FIELD_PERIODS),
        point_count,
        bforge.symmetric_coil_currents(values["coil_currents"], FIELD_PERIODS),
    )
    rotation = jnp.zeros((MODULAR_COIL_COUNT, point_count))

    def peak(width: jax.Array, ratio: jax.Array) -> jax.Array:
        """Peak field of the sampled places, in T."""
        return maximum(
            _first_coils_field_strength(*whole, (width, ratio, rotation), side_point_count)
        )

    return jax.jit(jax.value_and_grad(peak, argnums=(0, 1)))


def plant_peak_field(peak: float, slopes: FloatArray, factor: float, ratio: float) -> float:
    r"""Give the peak field of the plant at the size and the current of the coils.

    With the value :math:`\hat B` and the derivatives :math:`B_w` and :math:`B_r` of the peak
    field at the width :math:`\hat w` and the ratio :math:`\hat r` of the calibration, the
    form of `peak_coil_field` at the size and the current of the coils is

    .. math::

        B = \hat B + \hat w B_w \left[ 1 - \frac{\hat w}{w}
            \left( \frac{h(r)}{h(\hat r)} \right)^q \right], \qquad
        q = -\frac{B_r\, h(\hat r)}{\hat w B_w\, h'(\hat r)}.

    Parameters
    ----------
    peak : float
        The peak field at the calibration, in T.
    slopes : FloatArray
        Its derivatives with respect to the width, in T/m, and to the ratio, in T.
    factor : float
        The width of the winding pack over that of the calibration.
    ratio : float
        The ratio of its sides, dimensionless.

    Returns
    -------
    float
        The peak field of the plant, in T.
    """
    width_slope, ratio_slope = slopes
    bar = _bar_field_factor(ratio) / _bar_field_factor(PACK_RATIO)
    bar_slope = jax.grad(_bar_field_factor)(PACK_RATIO) / _bar_field_factor(PACK_RATIO)
    exponent = -ratio_slope / (PACK_WIDTH * width_slope * bar_slope)
    return float(peak + PACK_WIDTH * width_slope * (1.0 - bar**exponent / factor))


def print_limit() -> None:
    """Print how far the plant is from the largest field of the coils, which no grid samples."""
    _, differences = calibrated_plant(COIL_GRIDS[0])
    scale = coil_values()["smoothing_field_strength"]
    written = []
    for maximum in (partial(smooth_maximum, smoothing_scale=scale), jnp.max):
        case_peak = sampled_peak(COIL_GRIDS[0], maximum)
        peak, slopes = case_peak(PACK_WIDTH, PACK_RATIO)
        plant = plant_peak_field(float(peak), np.array(slopes, dtype=float), 0.5, PACK_RATIO)
        written.append(plant / float(case_peak(0.5 * PACK_WIDTH, PACK_RATIO)[0]) - 1.0)
    on_the_grid = sampled_field(COIL_GRIDS[0], PACK_WIDTH, PACK_RATIO)
    largest = np.argsort(on_the_grid, axis=None)[::-1][:2]
    offsets = np.linspace(-1.0, 1.0, SIDE_POINT_COUNT)
    places = [
        f"coil {coil + 1}, side {place // SIDE_POINT_COUNT + 1}, offset "
        f"{offsets[place % SIDE_POINT_COUNT]:+.2f}, point {point}"
        for coil, place, point in zip(*np.unravel_index(largest, on_the_grid.shape), strict=True)
    ]
    apart = float(np.diff(on_the_grid.flat[largest])[0])
    of_the_plant = differences(0.5, PACK_RATIO)[0]
    write(
        f"the grid of this case at 0.5 times the width: the plant {of_the_plant:+.4%}, "
        f"the form written here with the smooth maximum {written[0]:+.4%} and with the largest "
        f"place alone {written[1]:+.4%}"
    )
    write(f"  the two largest places at the calibration, {' and '.join(places)}: {apart:+.3e} T")
    packs = [(factor, PACK_RATIO) for factor in (*WIDTH_FACTORS, *MORE_WIDTH_FACTORS)]
    packs += [(1.0, ratio) for ratio in OTHER_RATIOS]
    scans = {
        pack: sampled_field(SCAN_GRID, pack[0] * PACK_WIDTH, pack[1])
        for pack in [(1.0, PACK_RATIO), *packs]
    }
    for point_count in LIMIT_POINT_COUNTS:
        field = unsampled_field(point_count)
        starts = search_starts(scans[1.0, PACK_RATIO])
        if point_count == SCAN_GRID[0]:
            sampled = scans[1.0, PACK_RATIO].reshape(MODULAR_COIL_COUNT, 4, SCAN_GRID[1], -1)
            offsets = list(np.linspace(-1.0, 1.0, SCAN_GRID[1]))
            difference = max(
                abs(
                    float(field(coil, side, jnp.asarray([turn, offset]), PACK_WIDTH, PACK_RATIO)[0])
                    / sampled[coil, side, offsets.index(offset), round(turn * point_count)]
                    - 1.0
                )
                for coil, side, turn, offset in starts
            )
            write(
                f"at the sampled places of the starts, against the sampled field: {difference:.1e}"
            )
        peak, slopes, where = largest_field(field, starts, (PACK_WIDTH, PACK_RATIO))
        write(f"{point_count} points for the integrals: at the calibration {peak:.6f} T {where}")
        write("  width, ratio, the plant over the coils less 1, and the largest field")
        for factor, ratio in packs:
            strength, _, where = largest_field(
                field, search_starts(scans[factor, ratio]), (factor * PACK_WIDTH, ratio)
            )
            plant = plant_peak_field(peak, slopes, factor, ratio)
            difference = plant / strength - 1.0
            write(f"  {factor:4.2f} {ratio:4.2f} {difference:+.3%}  {strength:.6f} T {where}")


def w7x_case(coil_grid: tuple[int, int] = COIL_GRIDS[0]) -> CoilCase:
    """Give the coils of W7-X with their grids.

    Parameters
    ----------
    coil_grid : tuple[int, int]
        Number of points on each coil and of places on each side of a cross-section.

    Returns
    -------
    CoilCase
        The coils of section 20.4.
    """
    return CoilCase(
        "the coils of W7-X",
        coil_assembly(coil_grid=coil_grid),
        coil_values(),
        FIELD_PERIODS,
        *coil_grid,
    )


def loads_on_each_coil(case: CoilCase, ratio: float) -> dict[str, Callable[[float], FloatArray]]:
    """Make the functions that give the force and the field along each coil given.

    Parameters
    ----------
    case : CoilCase
        The coils.
    ratio : float
        The width of the winding pack over its other side, dimensionless.

    Returns
    -------
    dict[str, Callable[[float], FloatArray]]
        By the name of the load, a function of the width of the winding pack in m that gives
        the magnitude of the force per length in N/m, or the largest field strength on each
        cross-section in T, of shape ``(C, N)``. Both are at the size and the current of the
        coils themselves: those of a design are in a fixed ratio to them.
    """
    currents = jnp.asarray(case.values["coil_currents"])
    given = currents.shape[0]
    whole = (
        bforge.symmetric_coil_set(case.values["coil_set_coefficients"], case.field_period_count),
        case.point_count,
        bforge.symmetric_coil_currents(currents, case.field_period_count),
    )

    @jax.jit
    def force(width: jax.Array) -> jax.Array:
        """Magnitude of the force per length at each point of the coils given, in N/m."""
        per_length = _first_coils_force_per_length(
            *whole, _regularization_length(width, ratio), given
        )
        return jnp.linalg.norm(per_length, axis=2)

    @jax.jit
    def field(width: jax.Array) -> jax.Array:
        """Largest field strength on each cross-section of the coils given, in T."""
        rotation = jnp.zeros((given, case.point_count))
        pack = (width, jnp.asarray(ratio), rotation)
        strength = _first_coils_field_strength(*whole, pack, case.side_point_count)
        return jnp.max(strength, axis=1)

    return {
        "force": lambda width: np.asarray(force(jnp.asarray(width))),
        "field": lambda width: np.asarray(field(jnp.asarray(width))),
    }


def leader(load: FloatArray) -> tuple[int, int]:
    """Find the coil and the point of the largest load.

    Parameters
    ----------
    load : FloatArray
        A load along each coil, of shape ``(C, N)``.

    Returns
    -------
    tuple[int, int]
        The coil and the point, both counted from zero.
    """
    coil, point = np.unravel_index(np.argmax(load), load.shape)
    return int(coil), int(point)


def nearest_switches(load: Callable[[float], FloatArray], width: float, end: float) -> str:
    """Say where another place and another coil first lead, going from a width one way.

    Parameters
    ----------
    load : Callable[[float], FloatArray]
        A load along each coil for a width in m, as `loads_on_each_coil` makes it.
    width : float
        The width to start from, in m.
    end : float
        The factor of that width to stop at, below or above 1.

    Returns
    -------
    str
        The factors of the width, to a step of ``WIDTH_STEP``, or that there is none.
    """
    step_count = round(abs(end - 1.0) / WIDTH_STEP)
    first_coil, last_point = leader(load(width))
    place_factor = None
    for factor in np.linspace(1.0, end, step_count + 1)[1:]:
        on_each_coil = load(float(factor) * width)
        coil, point = leader(on_each_coil)
        if coil != first_coil:
            place = "" if place_factor is None else f"another place from {place_factor:.2f}, "
            return f"{place}coil {coil + 1} from {factor:.2f}"
        point_count = on_each_coil.shape[1]
        drift = abs(point - last_point)
        if place_factor is None and min(drift, point_count - drift) > DRIFT_POINT_COUNT:
            place_factor = float(factor)
        last_point = point
    if place_factor is None:
        return f"none to {end:.2f}"
    return f"another place from {place_factor:.2f}, no other coil to {end:.2f}"


def print_leaders(case: CoilCase, result: bforge.OptimizationResult) -> None:
    """Print which coil bears the most at an optimum, and how near another one is.

    Parameters
    ----------
    case : CoilCase
        The coils.
    result : bforge.OptimizationResult
        The optimum of the loop around them.
    """
    width = float(result.values["reference_winding_pack_width"])
    ratio = float(result.values["reference_winding_pack_ratio"])
    for name, load in loads_on_each_coil(case, ratio).items():
        on_each_coil = load(width)
        if on_each_coil.shape[0] == 1:
            write(f"  largest {name}: the one coil given and its images bear the same")
            continue
        of_each = np.max(on_each_coil, axis=1)
        order = np.argsort(of_each)[::-1]
        below = 1.0 - of_each[order[1]] / of_each[order[0]]
        write(
            f"  largest {name}: coil {order[0] + 1} of {of_each.size}, the next is coil "
            f"{order[1] + 1}, {below:.2%} lower; who leads at other widths, as factors of this "
            f"one: narrower, {nearest_switches(load, width, WIDTH_RANGE[0])}; wider, "
            f"{nearest_switches(load, width, WIDTH_RANGE[1])}"
        )


def print_places() -> None:
    """Print where the largest force is at each width, and the plant against one place."""
    values = coil_values()
    coils = bforge.symmetric_coil_set(values["coil_set_coefficients"], FIELD_PERIODS)
    currents = bforge.symmetric_coil_currents(values["coil_currents"], FIELD_PERIODS)

    @jax.jit
    def forces(width: jax.Array) -> jax.Array:
        """Force per length at each point of the five coils, in N/m, of shape ``(5, N, 3)``."""
        force_per_length = bforge.winding_pack_set_force_per_length(
            coils, POINT_COUNT, currents, width, PACK_RATIO
        )
        return force_per_length[:MODULAR_COIL_COUNT]

    def largest(width: float) -> tuple[int, int]:
        """Coil and point of the largest force, both counted from zero."""
        size = np.linalg.norm(np.asarray(forces(jnp.asarray(width))), axis=2)
        coil, point = np.unravel_index(np.argmax(size), size.shape)
        return int(coil), int(point)

    place = largest(PACK_WIDTH)
    force, change = (
        np.asarray(result)[place]
        for result in jax.jvp(forces, (jnp.asarray(PACK_WIDTH),), (jnp.asarray(PACK_WIDTH),))
    )
    size = float(np.linalg.norm(force))
    cosine = float(force @ change) / size / float(np.linalg.norm(change))
    write(
        f"largest force at the design on coil {place[0] + 1}, point {place[1]}: {size:.6g} N/m; "
        f"its change with the width is at {np.degrees(np.arccos(cosine)):.1f} degrees from it"
    )
    write("width, the place of the largest force, and at the place of the design the line of the")
    write("plant, and a line for each component of the force, over the force of the coils less 1:")
    for factor in WIDTH_FACTORS:
        there = float(np.linalg.norm(np.asarray(forces(jnp.asarray(factor * PACK_WIDTH)))[place]))
        line = size + float(force @ change) / size * np.log(factor)
        vector = float(np.linalg.norm(force + change * np.log(factor)))
        coil, point = largest(factor * PACK_WIDTH)
        write(
            f"  {factor:4.1f}  coil {coil + 1}, point {point:3d}  {line / there - 1.0:+.2e}  "
            f"{vector / there - 1.0:+.2e}"
        )


def plant_problem(tests: ModuleType) -> tuple[object, ...]:
    """Give the plant around the coils as section 20.4 fixes it.

    Parameters
    ----------
    tests : ModuleType
        The module of ``tests/test_fidelity.py``, whose plant this one is but for the size,
        the winding pack and the limit on its toroidal width.

    Returns
    -------
    tuple[object, ...]
        The coils, their inputs, the inputs of the plant, the limits of its variables and
        its constraints, as ``best_plant`` of that module takes them.
    """
    design = {
        **tests.PLANT_DESIGN,
        "major_radius": 25.0,
        "winding_pack_width": 0.6,
        "winding_pack_ratio": 1.2,
    }
    variables = {
        **{name: pair for name, pair in tests.PLANT_LIMITS.items() if name != "winding_pack_ratio"},
        "major_radius": (15.0, 40.0),
        "winding_pack_width": (0.3, 1.5),
    }
    constraints = tuple(
        constraint
        for constraint in tests.PLANT_CONSTRAINTS
        if constraint.quantity != "toroidal_width"
    )
    return coil_assembly(), coil_values(), design, variables, constraints


def print_optimum(result: bforge.OptimizationResult, seconds: float, variables: dict) -> None:
    """Print an optimum.

    Parameters
    ----------
    result : bforge.OptimizationResult
        What the optimization returned.
    seconds : float
        How long it took, in s.
    variables : dict
        The variables with their limits.
    """
    write(
        f"{seconds:.0f} s, {result.iteration_count} iterations, converged {result.converged}: "
        f"{result.message}"
    )
    for name in (*variables, "cost_of_electricity", *COMPARED, "peak_winding_pack_stress"):
        write(f"  {name:28s} {float(result.values[name]):.12g}")
    write("  multipliers " + " ".join(f"{multiplier:.8g}" for multiplier in result.multipliers))


def print_coils_of(case: CoilCase, result: bforge.OptimizationResult) -> None:
    """Print the smallest gap between two winding packs at an optimum, and who bears the most.

    Parameters
    ----------
    case : CoilCase
        The coils.
    result : bforge.OptimizationResult
        The optimum of the loop, which has the winding pack at the size of the coils.
    """
    of_the_optimum = result.values
    size_ratio = of_the_optimum["major_radius"] / of_the_optimum["reference_major_radius"]
    pack = {
        "winding_pack_width": of_the_optimum["reference_winding_pack_width"],
        "winding_pack_ratio": of_the_optimum["reference_winding_pack_ratio"],
    }
    quantities = case.assembly.evaluate({**case.values, **pack})
    gap = float(quantities["coil_coil_clearance"] * size_ratio)
    layers = ("winding_pack_insulation_thickness", "coil_case_thickness")
    needed = 2.0 * sum(float(of_the_optimum.get(layer, 0.0)) for layer in layers)
    write(
        f"{case.name}: converged {result.converged}, winding pack "
        f"{float(of_the_optimum['winding_pack_width']):.4f} m wide, gap between neighbouring "
        f"winding packs {gap:.4f} m, of which the insulation and the case of two coils take "
        f"{needed:.3f} m"
    )
    print_leaders(case, result)


def run_optima() -> None:
    """Print the coils at the optima of section 20.3."""
    tests = fidelity_tests()
    loops = tests.two_loops_about_a_torus()
    for name, result in (
        ("two loops, least width", tests.least_width(loops)),
        ("two loops, free optimum", tests.free_optimum(tests.loop_corrections(loops))),
    ):
        print_coils_of(CoilCase(name, loops, tests.LOOP_VALUES, 1, 64, 3), result)
    coils = tests.coils_about(tests.BOUNDARY)
    result = tests.best_plant(
        coils, tests.COIL_VALUES, tests.PLANT_DESIGN, tests.PLANT_LIMITS, tests.PLANT_CONSTRAINTS
    )
    case = CoilCase("eighteen coils", coils, tests.COIL_VALUES, tests.FIELD_PERIODS, 64, 5)
    print_coils_of(case, result)


def print_packs() -> None:
    """Print how far the plant is from the eighteen coils of section 20.2 at other winding packs."""
    tests = fidelity_tests()
    coils = tests.coils_about(tests.BOUNDARY)
    for name, coil_set in (
        ("without an axis", tests.COILS_WITHOUT_AN_AXIS),
        ("with an axis", tests.COILS),
    ):
        reference = tests.reference_of(coils, coil_set)
        write(f"eighteen coils {name}: width over the design's, ratio, and the plant over the")
        write("  coils less 1: " + ", ".join(COMPARED))
        rows = []
        for factor, ratio in tests.OTHER_PACKS:
            plant, of_the_coils = tests.loads_with_pack(coil_set, reference, factor, ratio)
            rows.append(np.asarray(plant / of_the_coils)[:3] - 1.0)
            write(f"  {factor:4.2f} {ratio:4.2f} " + " ".join(f"{off:+.3e}" for off in rows[-1]))
        largest = np.max(np.abs(rows), axis=0)
        write("  the largest  " + " ".join(f"{off:.4%}" for off in largest))
        print_gaps_with_pack(tests, coil_set, reference)


def print_gaps_with_pack(
    tests: ModuleType, coil_set: FloatArray, reference: dict[str, jax.Array]
) -> None:
    """Print the plant's gap between neighbouring coils beside that of eighteen coils.

    Parameters
    ----------
    tests : ModuleType
        The module of `fidelity_tests`.
    coil_set : FloatArray
        The coils of half a field period, in m.
    reference : dict[str, jax.Array]
        Their numbers at the design of section 20.2.
    """
    gap = tests.gap_of_written_out_coils(coil_set, reference)
    length = tests.smoothing_length_at_the_design(reference)
    cover = (tests.DESIGN_CASE, tests.DESIGN_INSULATION)
    differences = []
    write("  the gap between two coils with their cases, and the plant's less it, in m:")
    for factor, ratio in ((1.0, tests.DESIGN_RATIO), *tests.OTHER_PACKS):
        design = jnp.asarray([tests.DESIGN_RADIUS, factor * tests.DESIGN_WIDTH, ratio, *cover])
        of_the_coils = float(gap(design, length))
        differences.append(float(tests.gap_of_the_plant(design, reference)) - of_the_coils)
        write(f"  {factor:4.2f} {ratio:4.2f} {of_the_coils:.6f} {differences[-1]:+.3e}")
    write(f"  the largest  {max(abs(difference) for difference in differences):.3e} m")


def print_loop_slopes() -> None:
    """Print the numbers of the gap between the two loops of section 21.2."""
    tests = fidelity_tests()
    loops = tests.two_loops_about_a_torus()
    pack = (tests.PACK_WIDTH, tests.PACK_RATIO, tests.LOOP_CASE, tests.LOOP_INSULATION)
    design = jnp.asarray([1.0, *pack])
    for length in (1.0e-4, 3.0e-5, 1.0e-5):
        values = {**tests.LOOP_VALUES, "smoothing_length": length}
        reference = bforge.coil_set_reference(loops, values, *design)
        write(
            f"smoothing length {length:.0e} m: radial slope "
            f"{float(reference['coil_coil_gap_radial_slope']):+.3e}, toroidal slope plus one "
            f"{float(reference['coil_coil_gap_toroidal_slope']) + 1.0:+.3e}, gap of the plant "
            f"{float(tests.gap_of_the_plant(design, reference)):.6f} m"
        )


def run_switch() -> None:
    """Run the loop on two problems whose optimum is where the largest force changes coils."""
    tests = fidelity_tests()
    case = w7x_case()
    force = loads_on_each_coil(case, PACK_RATIO)["force"]
    widths = PACK_WIDTH * np.arange(1.0, 2.0, WIDTH_STEP)
    first_coil = leader(force(PACK_WIDTH))[0]
    beyond = next(width for width in widths if leader(force(float(width)))[0] != first_coil)
    second_coil = leader(force(float(beyond)))[0]

    def lead(width: float) -> float:
        """Force on the first coil less that on the second, in N/m."""
        of_each = np.max(force(width), axis=1)
        return float(of_each[first_coil] - of_each[second_coil])

    switch = float(brentq(lead, PACK_WIDTH, float(beyond), xtol=1e-13))
    slopes = []
    for factor in (0.999, 1.001):
        ends = [float(np.max(force(factor * switch * end))) for end in (1.0 - 1e-4, 1.0 + 1e-4)]
        slopes.append((ends[1] - ends[0]) / (2e-4 * float(np.max(force(factor * switch)))))
    write(
        f"the largest force goes from coil {first_coil + 1} to coil {second_coil + 1} at a width "
        f"of {switch:.6f} m, {switch / PACK_WIDTH:.4f} of the design's; below it the force goes as "
        f"the width to the power {slopes[0]:+.4f}, and above it {slopes[1]:+.4f}"
    )

    values = case.values
    size = float(case.assembly.evaluate(values)["major_radius"])
    fixed = {
        "major_radius": size,
        "coil_current": COIL_CURRENT,
        "winding_pack_ratio": PACK_RATIO,
    }
    stress = float(
        case.assembly.evaluate({**values, "winding_pack_width": switch})["peak_winding_pack_stress"]
    )

    def corrections(design: dict[str, ArrayLike]) -> dict[str, jax.Array]:
        """Take the numbers of the coils at the winding pack of a design."""
        pack = (design["winding_pack_width"], design["winding_pack_ratio"], *PACK_COVER)
        return bforge.coil_set_reference(case.assembly, values, design["major_radius"], *pack)

    limits = {"winding_pack_width": (0.05, 0.5)}
    for start in (0.10, PACK_WIDTH, 0.40):
        result = bforge.optimize_with_corrections(
            bforge.assemble(tests.LOOP_MODELS),
            "winding_pack_width",
            limits,
            corrections=corrections,
            fixed=fixed,
            constraints=[bforge.at_most("peak_winding_pack_stress", stress)],
            start={"winding_pack_width": start},
        )
        write(
            f"least width for the stress at the switch, from {start:.2f} m: converged "
            f"{result.converged}, {float(result.values['winding_pack_width']) / switch - 1.0:+.1e} "
            f"of the width of the switch from it; {result.message}"
        )

    # The weight with which the sum falls towards the switch from both sides.
    weight = 1.0 - 0.5 * sum(slopes)
    with_total = {
        **tests.LOOP_MODELS,
        "total": lambda winding_pack_width, peak_winding_pack_stress: (
            weight * winding_pack_width / switch + peak_winding_pack_stress / stress
        ),
    }
    designs = []

    def recorded(design: dict[str, ArrayLike]) -> dict[str, jax.Array]:
        """Keep the width of each design that the loop comes to."""
        designs.append(float(design["winding_pack_width"]) / switch - 1.0)
        return corrections(design)

    result = bforge.optimize_with_corrections(
        bforge.assemble(with_total),
        "total",
        limits,
        corrections=recorded,
        fixed=fixed,
        start={"winding_pack_width": PACK_WIDTH},
    )
    write(
        f"a sum whose least value is at the switch: converged {result.converged}; "
        f"{result.message}; distance of each design from the switch, over its width: "
        + " ".join(f"{design:+.2%}" for design in designs)
    )

    def stress_of_the_coils(winding_pack_width: jax.Array) -> jax.Array:
        """Stress on the insulation by the coils themselves, at their size and current, in Pa."""
        quantities = case.assembly.evaluate({**values, "winding_pack_width": winding_pack_width})
        return quantities["peak_winding_pack_stress"]

    with_the_coils = bforge.assemble(
        {"peak_winding_pack_stress": stress_of_the_coils, "total": with_total["total"]}
    )
    direct = bforge.optimize(
        with_the_coils, "total", limits, start={"winding_pack_width": PACK_WIDTH}
    )
    totals = [
        float(with_the_coils.evaluate({"winding_pack_width": switch * (1.0 + design)})["total"])
        for design in designs[-2:]
    ]
    least = float(direct.values["total"])
    write(
        f"the same sum by optimize with the coils in it: converged {direct.converged}, "
        f"{float(direct.values['winding_pack_width']) / switch - 1.0:+.1e} of the width of the "
        "switch from it; the last two designs of the loop are "
        + " and ".join(f"{total / least - 1.0:.2%}" for total in totals)
        + " above its least value"
    )


def run_loop() -> None:
    """Find the cheapest plant with the loop, keep it and print the gap between its coils."""
    tests = fidelity_tests()
    coils, values, design, variables, constraints = plant_problem(tests)
    start = time.time()
    result = tests.best_plant(coils, values, design, variables, constraints)
    print_optimum(result, time.time() - start, variables)
    print_coils_of(w7x_case(), result)
    DESIGN_FILE.parent.mkdir(parents=True, exist_ok=True)
    kept = {name: np.asarray(result.values[name]) for name in (*variables, "cost_of_electricity")}
    np.savez(DESIGN_FILE, multipliers=np.array(result.multipliers), **kept)


def run_direct() -> None:
    """Find the same optimum with the coils in the plant, and compare it with the loop's."""
    tests = fidelity_tests()
    coils, values, design, variables, constraints = plant_problem(tests)
    start = time.time()
    result = tests.best_plant_with_its_coils(coils, values, design, variables, constraints)
    print_optimum(result, time.time() - start, variables)
    with np.load(DESIGN_FILE) as of_the_loop:
        for name, (lower, upper) in variables.items():
            move = float(of_the_loop[name] - result.values[name]) / (upper - lower)
            write(f"  {name:28s} {move:+.2e} of its limits from the loop; tolerance 1e-6")
        cost = float(of_the_loop["cost_of_electricity"] / result.values["cost_of_electricity"])
        write(f"  cost of electricity {cost - 1.0:+.2e}")


MODES = {
    "numbers": print_numbers,
    "forms": print_forms,
    "grids": print_grids,
    "limit": print_limit,
    "loop": run_loop,
    "direct": run_direct,
    "optima": run_optima,
    "packs": print_packs,
    "slopes": print_loop_slopes,
    "switch": run_switch,
}


if __name__ == "__main__":
    if len(sys.argv) != 2 or sys.argv[1] not in MODES:
        raise SystemExit(f"give one of: {', '.join(MODES)}")
    MODES[sys.argv[1]]()
