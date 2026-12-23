r"""Evaluate ``bforge`` on the published coils of the stage-two case and on those it finds.

Section 19 of ``docs/validation.md`` has the cases and their tolerances. Run it from the
root of the repository::

    uv run python -W ignore validation/stage_two_coils.py published
    uv run python -W ignore validation/stage_two_coils.py compare
    uv run python -W ignore validation/stage_two_coils.py balance
    uv run python -W ignore validation/stage_two_coils.py peak
    uv run python -W ignore validation/stage_two_coils.py tangential

``published`` reads the optimum of the case of 18 m of F. Wechsung et al. (PNAS 119,
e2202084119 (2022)) from ``.reference/wechsung_2022_coils/``, as
``validation/simsopt_published_coils.py`` does, and prints the relative squared flux, the
sum of the lengths and the largest curvature of each coil by ``bforge`` beside the
numbers of the published log and of SIMSOPT, which that script printed (section 19.1). It
also prints the rotational transform on the magnetic axis of the coils beside that of the
configuration they are made for (section 20.1).
``compare`` reads the coils that ``validation/stage_two_optimization.py optimize`` keeps
in ``output/stage_two_optimization/`` and prints their flux, lengths and currents beside
the published ones (section 19.2). ``balance`` prints the multipliers of the two bounds
that hold those coils, which ``optimize`` gives only for a minimum that it has verified:
they are found by least squares from the gradients of the flux, of the length and of
the variance of the speed. ``peak`` takes those coils with their winding packs
and compares the largest field on each with the other coils as filaments on their centre
lines and as bundles of filaments (section 19.3). ``tangential`` measures, where the
field of each coil peaks, the component along the tangent of the field of a bundle that
fills its conductor and of the field that ``bforge`` has for the coil in its own
conductor, and what the difference of the two changes of the peak field. It takes the
bundle a second time with its frame turned so that it does not twist at the
cross-section, and one filament on the centre line (section 19.4).

The case, its grids and its inputs are those of ``validation/stage_two_optimization.py``,
which this script loads by its path. It is no test: it imports ``bforge``.
"""

import hashlib
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import jax
import jax.numpy as jnp
import numpy as np
from numpy.typing import NDArray

import bforge

FloatArray = NDArray[np.float64]

REPOSITORY = Path(__file__).resolve().parent.parent
PUBLISHED_RUN = "well_False_lengthbound_18.0_kap_5.0_msc_5.0_dist_0.1_fil_0_ig_7_order_16_expquad"
PUBLISHED_FILE = (
    REPOSITORY
    / ".reference"
    / "wechsung_2022_coils"
    / "best_xmin"
    / f"output__{PUBLISHED_RUN}__xmin.txt"
)
PUBLISHED_FILE_SHA_256 = "fa6e311041b19a667e32e55f8afb4033eb068a5186fe8da14ff1eea08b086f38"
# The last lines of the log of that run: "Jflux", "Lengths sum", "Curvatures",
# "Mean-Squared Curvatures", "Shortest distance" and "Currents".
PUBLISHED_FLUX = 4.761e-06
PUBLISHED_LENGTHS = np.array([4.74404322, 4.61186548, 4.40767561, 4.24614466])
PUBLISHED_LENGTH_SUM = 18.009728971755838
PUBLISHED_CURVATURES = np.array(
    [4.3256016469863185, 4.420941270384444, 4.287378305256569, 4.466882324050315]
)
PUBLISHED_MEAN_SQUARED_CURVATURES = np.array(
    [4.557030245592072, 4.845446031330286, 4.904730349587933, 4.978319456222668]
)
PUBLISHED_SHORTEST_DISTANCE = 0.1328728540314591
PUBLISHED_CURRENTS = np.array([100000.0, 99454.18158527356, 97431.54542985956, 93900.67868457756])
# What ``validation/simsopt_published_coils.py`` printed, with SIMSOPT 1.11.1: the flux
# with the definition "local", in m^2, the lengths, in m, and the largest curvatures,
# in 1/m.
SIMSOPT_FLUX = 4.760535309576554e-06
SIMSOPT_LENGTHS = np.array(
    [4.744043217018018, 4.611865480747633, 4.407675612207278, 4.2461446617829095]
)
SIMSOPT_CURVATURES = np.array(
    [4.325601646986318, 4.420941270384444, 4.287378305256568, 4.466882324050314]
)
# The tolerances of sections 19.1 and 19.2.
LOG_FLUX_TOLERANCE = 3.0e-4
SIMSOPT_FLUX_TOLERANCE = 1.0e-9
LENGTH_SUM_TOLERANCE = 1.0e-12
CURVATURE_TOLERANCE = 1.0e-10
OPTIMIZED_FLUX_TOLERANCE = 0.05
OPTIMIZED_LENGTH_TOLERANCE = 0.01
OPTIMIZED_CURRENT_TOLERANCE = 0.01
# The rotational transform on the magnetic axis of the configuration: M. Landreman and E. Paul,
# Phys. Rev. Lett. 128, 035001 (2022), arXiv:2108.03711, p. 3. And its tolerance, of section 20.1.
CONFIGURATION_TRANSFORM = 0.423
TRANSFORM_TOLERANCE = 0.002
# The winding packs of sections 19.3 and 19.4, in m, and the places on each side.
PACK_WIDTH = 0.06
PACK_RATIO = 1.5
PACK_ROTATION = 0.0
SIDE_PLACE_COUNT = 9
PEAK_FIELD_TOLERANCE = 0.01
TANGENTIAL_FRACTION_BOUND = 0.01


def write(line: str) -> None:
    """Write one line to the standard output.

    Parameters
    ----------
    line : str
        The line, without its end.
    """
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def load_case() -> ModuleType:
    """Import ``validation/stage_two_optimization.py``, which holds the case.

    Returns
    -------
    ModuleType
        The module, with the assembly, the grids, the inputs and the limits.
    """
    specification = importlib.util.spec_from_file_location(
        "stage_two_optimization", REPOSITORY / "validation" / "stage_two_optimization.py"
    )
    if specification is None or specification.loader is None:
        raise RuntimeError("validation/stage_two_optimization.py cannot be imported")
    module = importlib.util.module_from_spec(specification)
    specification.loader.exec_module(module)
    return module


def published_coils() -> tuple[FloatArray, FloatArray]:
    """Read the published optimum.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        The coefficients of the four coils, in m and of shape ``(4, 33, 3)``, and their
        currents, in A.

    Raises
    ------
    RuntimeError
        If the file is not the one that ``validation/papers.md`` lists.
    """
    if hashlib.sha256(PUBLISHED_FILE.read_bytes()).hexdigest() != PUBLISHED_FILE_SHA_256:
        raise RuntimeError(f"{PUBLISHED_FILE} is not the published file")
    published = np.loadtxt(PUBLISHED_FILE)
    # For each coil the 33 coefficients of x, then those of y, then those of z.
    coefficients = np.transpose(published[3:].reshape(4, 3, 33), (0, 2, 1))
    currents = 1.0e5 * np.concatenate([[1.0], published[:3]])
    return np.ascontiguousarray(coefficients), currents


def optimized_coils(case: ModuleType) -> tuple[FloatArray, FloatArray]:
    """Read the coils that the run of ``optimize`` kept.

    Parameters
    ----------
    case : ModuleType
        The module of the case.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        The coefficients, in m and of shape ``(4, 33, 3)``, and the currents, in A.
    """
    kept = np.load(case.KEPT / "coils.npz")
    return np.asarray(kept["coil_set_coefficients"]), np.asarray(kept["coil_currents"])


def shape_of_each_coil(case: ModuleType, coefficients: FloatArray) -> dict[str, FloatArray]:
    """Measure each coil of half a field period at its 160 points.

    Parameters
    ----------
    case : ModuleType
        The module of the case.
    coefficients : FloatArray
        The coefficients of the coils, in m, of shape ``(4, 33, 3)``.

    Returns
    -------
    dict[str, FloatArray]
        For each coil its length, in m, its largest curvature, in 1/m, the mean of its
        squared curvature along its length, in 1/m^2, the variance of its speed over
        its squared mean, and its least speed over its mean speed.
    """
    point_count = case.COIL_POINT_COUNT
    grid = case.parameter_grid(coefficients.shape[0], point_count)
    _, velocity = case.curve_and_derivative(coefficients, grid)
    speed = np.linalg.norm(velocity, axis=-1)
    curvature = np.stack(
        [np.asarray(bforge.curve_curvature(coil, point_count)) for coil in coefficients]
    )
    return {
        "length": np.array(
            [float(bforge.curve_length(coil, point_count)) for coil in coefficients]
        ),
        "largest_curvature": np.max(curvature, axis=1),
        "mean_squared_curvature": np.mean(curvature**2 * speed, axis=1) / np.mean(speed, axis=1),
        "speed_variance": np.array(
            [float(bforge.curve_speed_variance(coil, point_count)) for coil in coefficients]
        ),
        "least_speed": np.min(speed, axis=1) / np.mean(speed, axis=1),
    }


def shortest_distance(case: ModuleType, coefficients: FloatArray) -> float:
    """Find the least distance between points of two different coils of the torus.

    Parameters
    ----------
    case : ModuleType
        The module of the case.
    coefficients : FloatArray
        The coefficients of the coils of half a field period, in m.

    Returns
    -------
    float
        The least distance between one of the 160 points of a coil and one of another,
        among the sixteen coils, in m.
    """
    whole = np.asarray(bforge.symmetric_coil_set(coefficients, case.FIELD_PERIOD_COUNT))
    points = np.stack(
        [np.asarray(bforge.curve_position(coil, case.COIL_POINT_COUNT)) for coil in whole]
    )
    least = np.inf
    for first in range(points.shape[0]):
        for second in range(first):
            apart = np.linalg.norm(points[first][:, None, :] - points[second][None, :, :], axis=-1)
            least = min(least, float(np.min(apart)))
    return least


def quantities(
    case: ModuleType, coefficients: FloatArray, currents: FloatArray
) -> dict[str, float]:
    """Evaluate the assembly of the case on a set of coils.

    Parameters
    ----------
    case : ModuleType
        The module of the case.
    coefficients : FloatArray
        The coefficients of the coils of half a field period, in m.
    currents : FloatArray
        Their currents, in A.

    Returns
    -------
    dict[str, float]
        Every scalar quantity of ``stellarator_coils``, in SI units.
    """
    values = case.coils_assembly().evaluate(
        {**case.FIXED_INPUTS, "coil_set_coefficients": coefficients, "coil_currents": currents}
    )
    return {name: float(value) for name, value in values.items() if value.ndim == 0}


def verdict(difference: float, tolerance: float) -> str:
    """Say whether a difference is within its tolerance.

    Parameters
    ----------
    difference : float
        The difference, as it is compared.
    tolerance : float
        Its tolerance.

    Returns
    -------
    str
        The difference and the tolerance, with ``within`` or ``NOT within``.
    """
    word = "within" if abs(difference) <= tolerance else "NOT within"
    return f"{difference:.2e}, {word} {tolerance:g}"


def show_published() -> None:
    """Print ``bforge`` at the published optimum beside the log and SIMSOPT."""
    case = load_case()
    coefficients, currents = published_coils()
    values = quantities(case, coefficients, currents)
    shape = shape_of_each_coil(case, coefficients)
    flux = values["relative_squared_flux"]
    write(f"relative_squared_flux {flux!r} m^2")
    write(
        f"  against the log, {PUBLISHED_FLUX!r}: "
        f"{verdict(flux / PUBLISHED_FLUX - 1.0, LOG_FLUX_TOLERANCE)}"
    )
    write(
        f"  against SIMSOPT, {SIMSOPT_FLUX!r}: "
        f"{verdict(flux / SIMSOPT_FLUX - 1.0, SIMSOPT_FLUX_TOLERANCE)}"
    )
    length = values["coil_set_length"]
    write(
        f"coil_set_length {length!r} m against the log, {PUBLISHED_LENGTH_SUM!r}: "
        f"{verdict(length / PUBLISHED_LENGTH_SUM - 1.0, LENGTH_SUM_TOLERANCE)}"
    )
    write(f"largest curvatures {shape['largest_curvature'].tolist()} 1/m")
    curvature_difference = float(
        np.max(np.abs(shape["largest_curvature"] / PUBLISHED_CURVATURES - 1.0))
    )
    write(f"  against the log: {verdict(curvature_difference, CURVATURE_TOLERANCE)}")
    residue = values["closed_line_residue"]
    transform = case.FIELD_PERIOD_COUNT / np.pi * float(np.arcsin(np.sqrt(residue)))
    write(
        f"rotational transform on the axis {transform:.4f}, residue {residue:.6f}, against "
        f"{CONFIGURATION_TRANSFORM}: "
        f"{verdict(transform - CONFIGURATION_TRANSFORM, TRANSFORM_TOLERANCE)}"
    )
    write("reported only:")
    write(
        "  SIMSOPT against the log: sum of the lengths "
        f"{float(np.sum(SIMSOPT_LENGTHS)) / PUBLISHED_LENGTH_SUM - 1.0:.1e}, curvatures "
        f"{float(np.max(np.abs(SIMSOPT_CURVATURES / PUBLISHED_CURVATURES - 1.0))):.1e}, flux "
        f"{SIMSOPT_FLUX / PUBLISHED_FLUX - 1.0:.1e}"
    )
    write(f"  currents {currents.tolist()} A, the log's {PUBLISHED_CURRENTS.tolist()}")
    write(
        f"  lengths {shape['length'].tolist()} m, SIMSOPT's {SIMSOPT_LENGTHS.tolist()}, largest "
        f"difference {float(np.max(np.abs(shape['length'] / SIMSOPT_LENGTHS - 1.0))):.1e}"
    )
    write(
        f"  mean squared curvatures {shape['mean_squared_curvature'].tolist()} 1/m^2, the log's "
        f"{PUBLISHED_MEAN_SQUARED_CURVATURES.tolist()}"
    )
    write(
        f"  least distance between points of two coils {shortest_distance(case, coefficients)!r} "
        f"m, the log's {PUBLISHED_SHORTEST_DISTANCE!r}"
    )
    write(
        f"  speed_variance {values['speed_variance']:.3e}, of each coil "
        f"{[f'{entry:.3e}' for entry in shape['speed_variance']]}; least speed over the mean "
        f"{[f'{entry:.5f}' for entry in shape['least_speed']]}"
    )
    write(
        f"  bend_radius {values['bend_radius']!r} m, least radius "
        f"{1.0 / float(np.max(shape['largest_curvature']))!r} m; coil_coil_distance "
        f"{values['coil_coil_distance']!r} m"
    )
    held = coefficients[:, case.HELD_ROW, case.HELD_COMPONENT]
    write(f"  the coefficients that section 19.2 holds: {held.tolist()} m")


def show_comparison() -> None:
    """Print the coils that ``optimize`` found beside the published ones."""
    case = load_case()
    coefficients, currents = optimized_coils(case)
    reference, _ = published_coils()
    values = quantities(case, coefficients, currents)
    shape = shape_of_each_coil(case, coefficients)
    flux = values["relative_squared_flux"]
    write(
        f"relative_squared_flux {flux!r} m^2 against the log, {PUBLISHED_FLUX!r}: "
        f"{verdict(flux / PUBLISHED_FLUX - 1.0, OPTIMIZED_FLUX_TOLERANCE)}"
    )
    for coil in range(case.COIL_COUNT):
        length, reference_length = float(shape["length"][coil]), float(PUBLISHED_LENGTHS[coil])
        write(
            f"length of coil {coil}: {length!r} m against {reference_length!r}: "
            f"{verdict(length / reference_length - 1.0, OPTIMIZED_LENGTH_TOLERANCE)}"
        )
    for coil in range(1, case.COIL_COUNT):
        current, reference_current = float(currents[coil]), float(PUBLISHED_CURRENTS[coil])
        write(
            f"current of coil {coil}: {current!r} A against {reference_current!r}: "
            f"{verdict(current / reference_current - 1.0, OPTIMIZED_CURRENT_TOLERANCE)}"
        )
    write("reported only:")
    for name in ("coil_set_length", "bend_radius", "coil_coil_distance", "speed_variance"):
        write(f"  {name} {values[name]!r}")
    write(
        f"  largest curvatures {shape['largest_curvature'].tolist()} 1/m, the published "
        f"{PUBLISHED_CURVATURES.tolist()}"
    )
    write(
        f"  mean squared curvatures {shape['mean_squared_curvature'].tolist()} 1/m^2, the "
        f"published {PUBLISHED_MEAN_SQUARED_CURVATURES.tolist()}"
    )
    write(
        f"  least distance between points of two coils {shortest_distance(case, coefficients)!r} "
        f"m, the published {PUBLISHED_SHORTEST_DISTANCE!r}"
    )
    write(
        f"  speed variance of each coil {[f'{entry:.3e}' for entry in shape['speed_variance']]}, "
        f"least speed over the mean {[f'{entry:.5f}' for entry in shape['least_speed']]}"
    )
    forth = case.distance_between_coils(coefficients, reference)
    back = case.distance_between_coils(reference, coefficients)
    write(
        "  largest distance from each coil to the published coil of its place "
        f"{forth.tolist()} m, and from each published coil to it {back.tolist()} m"
    )
    for name, value in values.items():
        write(f"  {name} {value!r}")


def show_balance() -> None:
    """Print the multipliers that balance the gradient of the flux at the coils found.

    They are those of the bounds on the length and on the variance of the speed, by
    least squares over the variables of the optimization, each counted over the
    distance between its limits as ``optimize`` counts it. The other two constraints
    are not at their bounds, and no variable is on a limit.
    """
    case = load_case()
    coefficients, currents = optimized_coils(case)
    assembly = case.coils_assembly()
    limits = case.variables()
    spans = np.concatenate([(upper - lower)[upper > lower] for lower, upper in limits.values()])

    def scaled_gradient(name: str) -> FloatArray:
        """Differentiate one quantity with respect to the scaled variables."""

        def quantity(coil_set_coefficients: jax.Array, coil_currents: jax.Array) -> jax.Array:
            """Evaluate the quantity on a set of coils."""
            inputs = {
                **case.FIXED_INPUTS,
                "coil_set_coefficients": coil_set_coefficients,
                "coil_currents": coil_currents,
            }
            value: jax.Array = assembly.evaluate(inputs)[name]
            return value

        parts = jax.jit(jax.grad(quantity, argnums=(0, 1)))(
            jnp.asarray(coefficients), jnp.asarray(currents)
        )
        varied = [
            np.asarray(part)[upper > lower]
            for part, (lower, upper) in zip(parts, limits.values(), strict=True)
        ]
        return np.concatenate(varied) * spans

    flux = scaled_gradient("relative_squared_flux")
    held = np.stack([scaled_gradient("coil_set_length"), scaled_gradient("speed_variance")], axis=1)
    multipliers, *_ = np.linalg.lstsq(held, flux, rcond=None)
    left = flux - held @ multipliers
    write(f"largest component of the scaled gradient of the flux {np.max(np.abs(flux)):.3e} m^2")
    write(
        f"multiplier of the length {multipliers[0]:.6e} m^2 per m, of the variance of the speed "
        f"{multipliers[1]:.6e} m^2"
    )
    write(
        f"what they leave of the gradient: largest component {np.max(np.abs(left)):.3e} m^2, "
        f"{np.linalg.norm(left) / np.linalg.norm(flux):.3e} of its length"
    )
    alone, *_ = np.linalg.lstsq(held[:, :1], flux, rcond=None)
    left_alone = flux - held[:, 0] * alone[0]
    write(
        f"with the length alone: multiplier {alone[0]:.6e} m^2 per m, which leaves "
        f"{np.linalg.norm(left_alone) / np.linalg.norm(flux):.3e} of the length of the gradient"
    )
    values = quantities(case, coefficients, currents)
    write(
        "the multiplier of the length times the length over the flux: "
        f"{multipliers[0] * values['coil_set_length'] / values['relative_squared_flux']:.3f}"
    )
    write(
        "the multiplier of the variance times its bound over the flux: "
        f"{multipliers[1] * case.SPEED_VARIANCE_LIMIT / values['relative_squared_flux']:.3e}"
    )


def surface_offsets() -> FloatArray:
    """Give the places on the surface of a winding pack at which the field is sampled.

    Returns
    -------
    FloatArray
        The offsets along the normal and along the binormal of each place, in m, of
        shape ``(36, 2)``: 9 from corner to corner on each of the four sides, in the
        order of ``winding_pack_set_peak_field``.
    """
    side = np.linspace(-1.0, 1.0, SIDE_PLACE_COUNT)
    edge = np.ones(SIDE_PLACE_COUNT)
    normal = np.concatenate([side, side, edge, -edge]) * 0.5 * PACK_WIDTH
    binormal = np.concatenate([edge, -edge, side, side]) * 0.5 * PACK_WIDTH / PACK_RATIO
    return np.stack([normal, binormal], axis=1)


def places_of(
    coil: FloatArray,
    point_count: int,
    offsets: FloatArray,
    rotation: float | FloatArray = PACK_ROTATION,
) -> FloatArray:
    """Give the places at given offsets in every cross-section of a coil.

    Parameters
    ----------
    coil : FloatArray
        The coefficients of the centre line, in m, of shape ``(M, 3)``.
    point_count : int
        The number of cross-sections.
    offsets : FloatArray
        The offsets along the normal and along the binormal of the winding pack, in m,
        of shape ``(K, 2)``.
    rotation : float | FloatArray, optional
        The angle by which the winding pack is turned from the centroid frame, in rad,
        one value or one for each cross-section. The default is that of the case.

    Returns
    -------
    FloatArray
        The places, in m, of shape ``(K, N, 3)``.
    """
    centre = np.asarray(bforge.curve_position(coil, point_count))
    normal = np.asarray(bforge.winding_pack_normal(coil, point_count, rotation))
    binormal = np.asarray(bforge.winding_pack_binormal(coil, point_count, rotation))
    places: FloatArray = (
        centre[None]
        + offsets[:, 0, None, None] * normal[None]
        + offsets[:, 1, None, None] * binormal[None]
    )
    return places


def cell_offsets(normal_count: int, binormal_count: int) -> FloatArray:
    """Give the centres of the cells of a grid over the cross-section of a winding pack.

    Parameters
    ----------
    normal_count : int
        The number of cells along the normal.
    binormal_count : int
        The number of cells along the binormal.

    Returns
    -------
    FloatArray
        The offsets of the centres, in m, of shape ``(K, 2)``.
    """
    normal = ((np.arange(normal_count) + 0.5) / normal_count - 0.5) * PACK_WIDTH
    binormal = ((np.arange(binormal_count) + 0.5) / binormal_count - 0.5) * PACK_WIDTH / PACK_RATIO
    normal_grid, binormal_grid = np.meshgrid(normal, binormal, indexing="ij")
    offsets: FloatArray = np.stack([normal_grid.ravel(), binormal_grid.ravel()], axis=1)
    return offsets


def bundle_field(
    coil: FloatArray,
    current: float,
    position: FloatArray,
    cells: tuple[int, int],
    segment_count: int,
    rotation: float | FloatArray = PACK_ROTATION,
) -> FloatArray:
    """Sum the field of a bundle of filaments that fills the winding pack of a coil.

    Parameters
    ----------
    coil : FloatArray
        The coefficients of the centre line, in m, of shape ``(M, 3)``.
    current : float
        The current of the coil, in A, which the filaments share equally.
    position : FloatArray
        The points at which the field is taken, in m, of shape ``(P, 3)``.
    cells : tuple[int, int]
        The numbers of filaments along the normal and along the binormal.
    segment_count : int
        The number of segments of each filament.
    rotation : float | FloatArray, optional
        The angle by which the winding pack is turned from the centroid frame, in rad,
        one value or one for each vertex of a filament. The default is that of the
        case.

    Returns
    -------
    FloatArray
        The field, in T, of shape ``(P, 3)``. Each filament is a closed polyline that
        keeps its offsets along the normal and the binormal of the winding pack, as a
        turn of a wound conductor does, and its field is ``filament_magnetic_field``.
    """
    offsets = cell_offsets(*cells)
    vertices = places_of(coil, segment_count, offsets, rotation)
    vertices = np.concatenate([vertices, vertices[:, :1]], axis=1)
    points = jnp.asarray(position)
    one_filament = jax.jit(
        lambda filament: bforge.filament_magnetic_field(points, filament, current / len(offsets))
    )
    field = np.zeros(position.shape)
    for filament in vertices:
        field += np.asarray(one_filament(jnp.asarray(filament)))
    return field


def whole_coil_set(
    case: ModuleType, coefficients: FloatArray, currents: FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Give the sixteen coils of the torus from the four of half a field period.

    Parameters
    ----------
    case : ModuleType
        The module of the case.
    coefficients : FloatArray
        The coefficients of the four coils of half a field period, in m.
    currents : FloatArray
        Their currents, in A.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        The coefficients of the sixteen coils, in m, the four given first, and their
        currents, in A.
    """
    whole = np.asarray(bforge.symmetric_coil_set(coefficients, case.FIELD_PERIOD_COUNT))
    whole_currents = np.asarray(bforge.symmetric_coil_currents(currents, case.FIELD_PERIOD_COUNT))
    return whole, whole_currents


def other_coils(coil_count: int, coil: int) -> list[int]:
    """Give the indices of every coil but one.

    Parameters
    ----------
    coil_count : int
        The number of coils.
    coil : int
        The index of the coil left out.

    Returns
    -------
    list[int]
        The other indices, in order.
    """
    return [other for other in range(coil_count) if other != coil]


def own_field(
    coil: FloatArray,
    point_count: int,
    current: float,
    normal_offset: float | jax.Array,
    binormal_offset: float | jax.Array,
    rotation: float = PACK_ROTATION,
) -> jax.Array:
    """Take the field of a coil in its own winding pack, at one offset of every section.

    Parameters
    ----------
    coil : FloatArray
        The coefficients of the centre line, in m, of shape ``(M, 3)``.
    point_count : int
        The number of cross-sections.
    current : float
        The current of the coil, in A.
    normal_offset : float | jax.Array
        The offset along the normal of the winding pack, in m.
    binormal_offset : float | jax.Array
        The offset along the binormal of the winding pack, in m.
    rotation : float, optional
        The angle by which the winding pack is turned from the centroid frame, in rad.
        The default is that of the case.

    Returns
    -------
    jax.Array
        ``winding_pack_magnetic_field`` with the sides of the winding packs of the
        case, in T, of shape ``(N, 3)``.
    """
    return bforge.winding_pack_magnetic_field(
        coil,
        point_count,
        current,
        PACK_WIDTH,
        PACK_RATIO,
        rotation,
        normal_offset,
        binormal_offset,
    )


def peak_field_of_each_section(
    whole: FloatArray, point_count: int, whole_currents: FloatArray
) -> FloatArray:
    """Take the largest field of each cross-section of every coil by ``bforge``.

    Parameters
    ----------
    whole : FloatArray
        The coefficients of the coils of the torus, in m, of shape ``(C, M, 3)``.
    point_count : int
        The number of cross-sections of a coil.
    whole_currents : FloatArray
        Their currents, in A.

    Returns
    -------
    FloatArray
        ``winding_pack_set_peak_field`` with the winding packs of the case, in T, of
        shape ``(C, N)``.
    """
    return np.asarray(
        bforge.winding_pack_set_peak_field(
            whole,
            point_count,
            whole_currents,
            PACK_WIDTH,
            PACK_RATIO,
            PACK_ROTATION,
            SIDE_PLACE_COUNT,
        )
    )


def fields_on_the_surfaces(
    case: ModuleType,
    coefficients: FloatArray,
    currents: FloatArray,
    cells: tuple[int, int],
    segment_count: int,
) -> dict[str, FloatArray]:
    """Take the field at the sampled places of the four coils, with the others two ways.

    Parameters
    ----------
    case : ModuleType
        The module of the case.
    coefficients : FloatArray
        The coefficients of the four coils of half a field period, in m.
    currents : FloatArray
        Their currents, in A.
    cells : tuple[int, int]
        The numbers of filaments of a bundle along the normal and along the binormal.
    segment_count : int
        The number of segments of each filament of a bundle.

    Returns
    -------
    dict[str, FloatArray]
        ``own``, the field of each of the four coils in its own conductor at its 36
        places of each of its 160 cross-sections, in T and of shape ``(4, 36, 160, 3)``;
        ``lines`` and ``bundles``, the field of the fifteen other coils there as
        filaments on their centre lines and as bundles; ``places``, in m; and
        ``library``, the largest field of each cross-section by
        ``winding_pack_set_peak_field``, in T and of shape ``(4, 160)``.
    """
    point_count = case.COIL_POINT_COUNT
    whole, whole_currents = whole_coil_set(case, coefficients, currents)
    offsets = surface_offsets()
    shape = (case.COIL_COUNT, offsets.shape[0], point_count, 3)
    fields = {name: np.zeros(shape) for name in ("own", "lines", "bundles", "places")}
    for coil in range(case.COIL_COUNT):
        places = places_of(whole[coil], point_count, offsets)
        fields["places"][coil] = places
        fields["own"][coil] = np.asarray(
            jax.vmap(
                lambda normal_offset, binormal_offset, coil=coil: own_field(
                    whole[coil], point_count, whole_currents[coil], normal_offset, binormal_offset
                )
            )(jnp.asarray(offsets[:, 0]), jnp.asarray(offsets[:, 1]))
        )
        flat = places.reshape(-1, 3)
        others = other_coils(whole.shape[0], coil)
        fields["lines"][coil] = np.asarray(
            bforge.curve_set_magnetic_field(
                whole[others], point_count, whole_currents[others], flat
            )
        ).reshape(places.shape)
        for other in others:
            fields["bundles"][coil] += bundle_field(
                whole[other], float(whole_currents[other]), flat, cells, segment_count
            ).reshape(places.shape)
    fields["library"] = peak_field_of_each_section(whole, point_count, whole_currents)[
        : case.COIL_COUNT
    ]
    return fields


def show_peak_fields(case: ModuleType, coefficients: FloatArray, currents: FloatArray) -> None:
    """Print the largest field on each coil with the other coils taken two ways.

    Parameters
    ----------
    case : ModuleType
        The module of the case.
    coefficients : FloatArray
        The coefficients of the four coils of half a field period, in m.
    currents : FloatArray
        Their currents, in A.
    """
    fields = fields_on_the_surfaces(case, coefficients, currents, (6, 4), 4 * case.COIL_POINT_COUNT)
    with_lines = np.linalg.norm(fields["own"] + fields["lines"], axis=-1)
    with_bundles = np.linalg.norm(fields["own"] + fields["bundles"], axis=-1)
    rebuilt = np.max(with_lines, axis=1)
    write(
        "largest field of a cross-section, rebuilt here against winding_pack_set_peak_field: "
        f"largest relative difference {np.max(np.abs(rebuilt / fields['library'] - 1.0)):.2e}"
    )
    largest = float(np.max(with_lines))
    apart = np.linalg.norm(fields["bundles"] - fields["lines"], axis=-1)
    write(
        f"largest difference of the two fields at a place, over the largest field strength "
        f"{largest:.6f} T: {np.max(apart) / largest:.2e}"
    )
    whole, whole_currents = whole_coil_set(case, coefficients, currents)
    for coil in range(case.COIL_COUNT):
        peak_lines = float(np.max(with_lines[coil]))
        peak_bundles = float(np.max(with_bundles[coil]))
        place, point = np.unravel_index(np.argmax(with_lines[coil]), with_lines[coil].shape)
        write(
            f"coil {coil}: peak field {peak_lines:.6f} T with centre lines, at place {place} of "
            f"cross-section {point}, and {peak_bundles:.6f} T with bundles: "
            f"{verdict(peak_bundles / peak_lines - 1.0, PEAK_FIELD_TOLERANCE)}"
        )
        position = fields["places"][coil, place, point][None]
        finer = np.zeros(3)
        for other in other_coils(whole.shape[0], coil):
            finer += bundle_field(
                whole[other],
                float(whole_currents[other]),
                position,
                (12, 8),
                8 * case.COIL_POINT_COUNT,
            )[0]
        change = np.linalg.norm(finer - fields["bundles"][coil, place, point])
        others_strength = float(np.linalg.norm(fields["lines"][coil, place, point]))
        write(
            f"  there the field of the others is {others_strength:.6f} T with centre lines, and "
            "bundles of 12 by 8 filaments with 1280 segments change that of bundles of 6 by 4 "
            f"with 640 by {change / peak_lines:.2e} of the peak field"
        )


def frame_twist(
    coil: FloatArray, vertex_count: int, rotation: float | FloatArray
) -> tuple[FloatArray, FloatArray]:
    """Measure how the frame of a winding pack turns about the tangent along a coil.

    Parameters
    ----------
    coil : FloatArray
        The coefficients of the centre line, in m, of shape ``(M, 3)``.
    vertex_count : int
        The number of points of the centre line at which the frame is taken.
    rotation : float | FloatArray
        The angle by which the winding pack is turned from the centroid frame, in rad,
        one value or one for each point.

    Returns
    -------
    tuple[FloatArray, FloatArray]
        For each point, the angle by which the frame of the winding pack turns about
        the tangent up to the next point, its normal towards its binormal, in rad, and
        the distance to that point, in m, each of shape ``(K,)``. The angle is taken
        against the mean of the frames at the two points, so that the rate, the angle
        over the distance, has an error of second order in the distance. Taken
        against the frame at the first point, the rate is off by half the distance
        times the product of the two components of the curvature.
    """
    centre = np.asarray(bforge.curve_position(coil, vertex_count))
    normal = np.asarray(bforge.winding_pack_normal(coil, vertex_count, rotation))
    binormal = np.asarray(bforge.winding_pack_binormal(coil, vertex_count, rotation))
    next_normal = np.roll(normal, -1, axis=0)
    next_binormal = np.roll(binormal, -1, axis=0)
    turn: FloatArray = np.arctan2(
        np.sum(next_normal * binormal, axis=1) - np.sum(normal * next_binormal, axis=1),
        np.sum(next_normal * normal, axis=1) + np.sum(next_binormal * binormal, axis=1),
    )
    step: FloatArray = np.linalg.norm(np.roll(centre, -1, axis=0) - centre, axis=1)
    return turn, step


def twist_rate(turn: FloatArray, step: FloatArray, vertex: int) -> float:
    """Give the rate at which a frame turns about the tangent at one point of a coil.

    Parameters
    ----------
    turn : FloatArray
        The angle by which the frame turns from each point to the next, in rad.
    step : FloatArray
        The distance from each point to the next, in m.
    vertex : int
        The index of the point.

    Returns
    -------
    float
        The mean of the rates of the two steps that meet at the point, in rad/m.
    """
    return 0.5 * float(turn[vertex] / step[vertex] + turn[vertex - 1] / step[vertex - 1])


def rotation_without_twist(
    turn: FloatArray, step: FloatArray, vertex: int
) -> tuple[FloatArray, float]:
    """Give the rotation of a winding pack whose frame does not twist at one point.

    The rate at which the frame turns about the tangent changes along the coil. Its
    mean cannot be taken off a frame that closes. What the rate has beyond that mean
    is taken off, times one factor for the whole coil, which is chosen so that no
    twist is left at the point. The frame is left as it is at the point.

    Parameters
    ----------
    turn : FloatArray
        The angle by which the frame turns from each point to the next, in rad, of
        shape ``(K,)``.
    step : FloatArray
        The distance from each point to the next, in m, of shape ``(K,)``.
    vertex : int
        The index of the point.

    Returns
    -------
    tuple[FloatArray, float]
        The angle by which the winding pack is to be turned from that frame at each
        point, in rad, of shape ``(K,)`` and zero at the point given, and the factor.
    """
    mean_rate = float(np.sum(turn) / np.sum(step))
    local_rate = twist_rate(turn, step, vertex)
    factor = local_rate / (local_rate - mean_rate)
    turned = np.concatenate([[0.0], np.cumsum(turn)[:-1]])
    distance = np.concatenate([[0.0], np.cumsum(step)[:-1]])
    beyond_the_mean = turned - mean_rate * distance
    # A positive rotation turns the normal towards minus the binormal.
    rotation: FloatArray = factor * (beyond_the_mean - beyond_the_mean[vertex])
    return rotation, factor


def strength_change(field: FloatArray, tangent: FloatArray, added: float) -> tuple[float, float]:
    """Give what a field added along a tangent changes of the strength of a field.

    Parameters
    ----------
    field : FloatArray
        The field, in T, of shape ``(3,)``.
    tangent : FloatArray
        The unit tangent, of shape ``(3,)``.
    added : float
        The field added along the tangent, in T.

    Returns
    -------
    tuple[float, float]
        The change of the field strength over that strength, and the part of it that
        is of first order in the field added: that field times the component of the
        field along the tangent, over the squared strength.
    """
    strength = float(np.linalg.norm(field))
    change = float(np.linalg.norm(field + added * tangent)) / strength - 1.0
    return change, added * float(field @ tangent) / strength**2


def show_bundle_fraction(
    bundle: FloatArray, lines: FloatArray, tangent: FloatArray, name: str
) -> None:
    """Print the three numbers that section 19.4 fixed before the run, for one bundle.

    Parameters
    ----------
    bundle : FloatArray
        The field of the bundle of the coil at the place, in T, of shape ``(3,)``.
    lines : FloatArray
        The field of the other coils there, as filaments on their centre lines, in T.
    tangent : FloatArray
        The unit tangent of the coil at the cross-section.
    name : str
        The numbers of filaments and of segments of the bundle, in words.
    """
    along = float(bundle @ tangent)
    whole_field = bundle + lines
    whole_strength = float(np.linalg.norm(whole_field))
    without = float(np.linalg.norm(whole_field - along * tangent))
    fraction = abs(along) / float(np.linalg.norm(bundle))
    word = "below" if fraction < TANGENTIAL_FRACTION_BOUND else "NOT below"
    of_whole = abs(along) / whole_strength
    write(
        f"  bundle of {name}: f = {fraction:.2e} of its own "
        f"field, {word} {TANGENTIAL_FRACTION_BOUND:g}, and {of_whole:.2e} of the whole "
        f"field of {whole_strength:.6f} T, whose strength changes by "
        f"{1.0 - without / whole_strength:.2e} of itself without it"
    )


def show_what_the_library_lacks(
    bundle: FloatArray, own: FloatArray, lines: FloatArray, tangent: FloatArray
) -> None:
    """Print what the tangential field that the library lacks changes of its field.

    Parameters
    ----------
    bundle : FloatArray
        The field of the bundle of the coil at the place, in T, of shape ``(3,)``.
    own : FloatArray
        The field of the coil in its own conductor there by ``bforge``, in T.
    lines : FloatArray
        The field of the other coils there, as filaments on their centre lines, in T.
    tangent : FloatArray
        The unit tangent of the coil at the cross-section.
    """
    along = float(bundle @ tangent)
    lacking = along - float(own @ tangent)
    in_the_set, in_the_set_first = strength_change(own + lines, tangent, lacking)
    alone, alone_first = strength_change(own, tangent, lacking)
    fraction = abs(along) / float(np.linalg.norm(bundle))
    write(
        f"    it has {along:+.4e} T along the tangent, of which the library's own field lacks "
        f"{lacking:+.4e} T; with that added, the library's field of "
        f"{float(np.linalg.norm(own + lines)):.6f} T changes by {in_the_set:+.2e} of itself, "
        f"{in_the_set_first:+.2e} of it at first order, and its field of the coil alone, "
        f"{float(np.linalg.norm(own)):.6f} T, by {alone:+.2e}, {alone_first:+.2e} of it at first "
        f"order, where f^2 / 2 is {0.5 * fraction**2:.2e}"
    )


def show_centre_line_filament(
    coil: FloatArray, current: float, segment_count: int, position: FloatArray, tangent: FloatArray
) -> None:
    """Print the field along the tangent of one filament on the centre line of a coil.

    A filament on the centre line cannot wind around it. Its field is taken at a place
    of the conductor and at the place that mirrors it through the nearest point of the
    centre line.

    Parameters
    ----------
    coil : FloatArray
        The coefficients of the centre line, in m, of shape ``(M, 3)``.
    current : float
        The current of the coil, in A.
    segment_count : int
        The number of segments of the filament.
    position : FloatArray
        The place, in m, of shape ``(3,)``.
    tangent : FloatArray
        The unit tangent of the coil at the cross-section of the place.
    """
    vertices = np.asarray(bforge.curve_filament_vertices(coil, segment_count))
    centre = vertices[np.argmin(np.linalg.norm(vertices - position, axis=1))]
    both = np.stack([position, 2.0 * centre - position])
    along = np.asarray(bforge.filament_magnetic_field(both, vertices, current)) @ tangent
    write(
        f"  one filament on the centre line has {along[0]:+.4e} T along the tangent there and "
        f"{along[1]:+.4e} T at the place mirrored through the centre line, "
        f"{0.5 * (along[0] + along[1]):+.4e} T in the mean of the two"
    )


def show_frame_twist(coil: FloatArray, vertex_count: int, vertex: int) -> None:
    """Print how the frame of a coil twists at one point, with and without its twist there.

    Parameters
    ----------
    coil : FloatArray
        The coefficients of the centre line, in m, of shape ``(M, 3)``.
    vertex_count : int
        The number of points of the centre line at which the frame is taken.
    vertex : int
        The index of the point.
    """
    turn, step = frame_twist(coil, vertex_count, PACK_ROTATION)
    turned, factor = rotation_without_twist(turn, step, vertex)
    left = twist_rate(*frame_twist(coil, vertex_count, PACK_ROTATION + turned), vertex)
    write(
        f"  the frame turns about the tangent by {twist_rate(turn, step, vertex):+.4f} rad/m at "
        f"the cross-section and by {float(np.sum(turn) / np.sum(step)):+.4f} rad/m in the mean "
        f"along the coil; with what it has beyond the mean taken off {factor:.4f} times it turns "
        f"by {left:+.1e} rad/m at the cross-section"
    )


def bundle_without_twist(
    coil: FloatArray,
    current: float,
    position: FloatArray,
    cells: tuple[int, int],
    segment_count: int,
    vertex: int,
) -> FloatArray:
    """Sum the field of a bundle whose frame is turned so that it does not twist at a point.

    Parameters
    ----------
    coil : FloatArray
        The coefficients of the centre line, in m, of shape ``(M, 3)``.
    current : float
        The current of the coil, in A.
    position : FloatArray
        The points at which the field is taken, in m, of shape ``(P, 3)``.
    cells : tuple[int, int]
        The numbers of filaments along the normal and along the binormal.
    segment_count : int
        The number of segments of each filament.
    vertex : int
        The index of the vertex of the centre line at which the frame does not twist.

    Returns
    -------
    FloatArray
        The field, in T, of shape ``(P, 3)``, with the frame of the case turned by the
        angle of ``rotation_without_twist``.
    """
    turned, _ = rotation_without_twist(*frame_twist(coil, segment_count, PACK_ROTATION), vertex)
    return bundle_field(coil, current, position, cells, segment_count, PACK_ROTATION + turned)


def show_tangential_fractions(
    case: ModuleType, coefficients: FloatArray, currents: FloatArray
) -> None:
    """Print the field along the tangent of each coil where its field peaks.

    Parameters
    ----------
    case : ModuleType
        The module of the case.
    coefficients : FloatArray
        The coefficients of the four coils of half a field period, in m.
    currents : FloatArray
        Their currents, in A.
    """
    point_count = case.COIL_POINT_COUNT
    segment_count = 8 * point_count
    whole, whole_currents = whole_coil_set(case, coefficients, currents)
    offsets = surface_offsets()
    library = peak_field_of_each_section(whole, point_count, whole_currents)
    for coil in range(case.COIL_COUNT):
        point = int(np.argmax(library[coil]))
        places = places_of(whole[coil], point_count, offsets)[:, point]
        own = np.stack(
            [
                np.asarray(
                    own_field(
                        whole[coil],
                        point_count,
                        whole_currents[coil],
                        normal_offset,
                        binormal_offset,
                    )
                )[point]
                for normal_offset, binormal_offset in offsets
            ]
        )
        others = other_coils(whole.shape[0], coil)
        lines = np.asarray(
            bforge.curve_set_magnetic_field(
                whole[others], point_count, whole_currents[others], places
            )
        )
        strength = np.linalg.norm(own + lines, axis=-1)
        place = int(np.argmax(strength))
        tangent = np.asarray(bforge.curve_tangent(whole[coil], point_count))[point]
        write(
            f"coil {coil}: peak field {strength[place]:.6f} T at place {place} of cross-section "
            f"{point}, {library[coil, point]:.6f} T by winding_pack_set_peak_field"
        )
        regularized = np.asarray(
            bforge.winding_pack_self_magnetic_field(
                whole[coil], point_count, whole_currents[coil], PACK_WIDTH, PACK_RATIO
            )
        )[point]
        write(
            f"  the library's own field has {float(own[place] @ tangent):+.4e} T along the tangent "
            f"there, and winding_pack_self_magnetic_field {float(regularized @ tangent):+.4e} T"
        )
        current = float(whole_currents[coil])
        show_centre_line_filament(whole[coil], current, segment_count, places[place], tangent)
        show_frame_twist(whole[coil], segment_count, point * segment_count // point_count)
        here = places[place][None]
        for cells, segments in (
            ((16, 16), segment_count),
            ((32, 32), segment_count),
            ((16, 16), 4 * segment_count),
        ):
            bundle = bundle_field(whole[coil], current, here, cells, segments)[0]
            name = f"{cells[0]} by {cells[1]} filaments with {segments} segments"
            show_bundle_fraction(bundle, lines[place], tangent, name)
            show_what_the_library_lacks(bundle, own[place], lines[place], tangent)
            along = float(bundle @ tangent)
            vertex = point * segments // point_count
            without_twist = float(
                bundle_without_twist(whole[coil], current, here, cells, segments, vertex)[0]
                @ tangent
            )
            write(
                f"    with the frame turned so that it does not twist at the cross-section it has "
                f"{without_twist:+.4e} T along the tangent: the twist gives "
                f"{1.0 - without_twist / along:.3f} of the first"
            )


def main(arguments: list[str]) -> None:
    """Run what the arguments ask for.

    Parameters
    ----------
    arguments : list[str]
        ``published``, ``compare``, ``balance``, ``peak`` or ``tangential``.
    """
    if arguments == ["published"]:
        show_published()
    elif arguments == ["compare"]:
        show_comparison()
    elif arguments == ["balance"]:
        show_balance()
    elif arguments == ["peak"]:
        case = load_case()
        show_peak_fields(case, *optimized_coils(case))
    elif arguments == ["tangential"]:
        case = load_case()
        show_tangential_fractions(case, *optimized_coils(case))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
