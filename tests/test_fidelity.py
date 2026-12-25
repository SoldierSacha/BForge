"""Tests of the numbers that the plant takes from a coil set, and of the loop that corrects it.

Sections 20.1 to 20.3 of ``docs/validation.md`` have the cases and the tolerances, which
were committed before the module and these tests were written, and sections 21.2 and 21.3
those of the gap between neighbouring coils, which were committed before anything was run on
them. Expected values come from three places, and none from the module:

- closed forms on coaxial loops: the hoop force of a circular coil and its
  self-inductance, with the geometric mean distance of a rectangle from itself, the
  field and the mutual inductance of the other loop in complete elliptic integrals, and
  the gap between two rings of rectangular cross-section, as rings and as the straight
  pieces and lines that stand for them with a number of points;
- the same coil set written out at the size and the currents of the design, which
  `stellarator_coils` evaluates as any other;
- optima that are known otherwise: the roots of those closed forms, and `optimize` on a
  plant that has the results of the coils themselves in the place of its models.

Of the invariants CLAUDE.md lists, two apply and are tested. Symmetry: the numbers of a
coil set do not depend on the size of the design but through its winding pack. And
linearity in the currents: the field follows them and the force their square, which the
coils at the currents of the design show. Zero divergence and the far-field limit do not
apply: no function here gives a field at a point.
"""

from collections.abc import Callable, Mapping, Sequence

import jax
import jax.numpy as jnp
import numpy as np
import pytest
from numpy.testing import assert_allclose
from numpy.typing import ArrayLike, NDArray
from scipy.optimize import brentq
from scipy.special import ellipe, ellipk

from bforge import (
    KEV,
    MU_0,
    YEAR,
    Assembly,
    Constraint,
    OptimizationResult,
    assemble,
    at_least,
    at_most,
    coil_coil_gap,
    coil_current,
    coil_plasma_distance,
    coil_set_inductance,
    coil_set_reference,
    coil_thickness,
    coil_toroidal_thickness,
    optimize,
    optimize_with_corrections,
    peak_coil_field,
    peak_force_per_length,
    peak_winding_pack_stress,
    stellarator_coils,
    stellarator_plant,
)
from bforge.assembly import ModelFunction
from bforge.fidelity import Corrections

FloatArray = NDArray[np.float64]

# ----------------------------------------------------------------------------------
# Two coaxial loops: the closed forms of section 20.1 and the first optima of 20.3.
# ----------------------------------------------------------------------------------

LOOP_CURRENT = 1.0e5
LOOP_DISTANCE = 1.6
PACK_WIDTH = 0.06
PACK_RATIO = 1.5
# The case and the insulation around the winding pack of a loop, in m: section 21.2.
LOOP_CASE = 0.010
LOOP_INSULATION = 0.002
# The circle of radius 1 m in the plane z = 0.8 m: the constant, the sine and the cosine.
LOOP: FloatArray = np.array([[0.0, 0.0, 0.8], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]])
LOOP_VALUES: dict[str, ArrayLike] = {
    "coil_set_coefficients": LOOP[None],
    "coil_currents": np.array([LOOP_CURRENT]),
    "winding_pack_rotation": 0.0,
    "tape_width": 0.004,
    "smoothing_length": 1.0e-4,
    "smoothing_force_per_length": 1.0e-3,
    "smoothing_field_strength": 1.0e-4,
    "smoothing_strain": 1.0e-6,
}


def two_loops_about_a_torus(point_count: int = 64) -> Assembly:
    """The loop and its image under the symmetry, 1.6 m apart, about a torus."""
    return stellarator_coils(1, point_count, 3, np.array([[[1.0, 0.0]], [[0.3, 0.3]]]), 8, 4)


@pytest.fixture(scope="module")
def loops() -> Assembly:
    """The assembly of the two loops, made once."""
    return two_loops_about_a_torus()


def mean_distance(width: float, ratio: float) -> float:
    """Geometric mean distance of a rectangle from itself, in m.

    It is the exponential of the mean, over two points of the rectangle, of the logarithm
    of their distance, with the integral done for the sides ``width`` and ``width / ratio``:
    ``test_the_mean_distance_is_the_mean_of_the_logarithm`` does it by quadrature.
    """
    one, other = width, width / ratio
    diagonal = one**2 + other**2
    logarithm = (
        np.log(np.sqrt(diagonal))
        - one**2 / (12.0 * other**2) * np.log(diagonal / one**2)
        - other**2 / (12.0 * one**2) * np.log(diagonal / other**2)
        + 2.0 * one / (3.0 * other) * np.arctan(other / one)
        + 2.0 * other / (3.0 * one) * np.arctan(one / other)
        - 25.0 / 12.0
    )
    return float(np.exp(logarithm))


def loop_force(width: float) -> float:
    """Force per length on one of the two loops of 100 kA, in N/m, in closed form.

    The hoop force of a coil of radius 1 m is ``mu_0 I^2 (ln(8 / lambda) - 1) / (4 pi)``,
    and the other loop adds the current times its field, in complete elliptic integrals of
    the parameter ``m = 4 / (4 + z^2)`` at the same radius and the distance ``z``.
    """
    hoop = (
        MU_0
        * LOOP_CURRENT**2
        / (4.0 * np.pi)
        * (np.log(8.0 / mean_distance(width, PACK_RATIO)) - 1.0)
    )
    parameter = 4.0 / (4.0 + LOOP_DISTANCE**2)
    first, second = ellipk(parameter), ellipe(parameter)
    factor = MU_0 * LOOP_CURRENT / (2.0 * np.pi * np.sqrt(4.0 + LOOP_DISTANCE**2))
    axial_field = factor * (first - second)
    radial_field = (
        factor * LOOP_DISTANCE * (second * (2.0 + LOOP_DISTANCE**2) / LOOP_DISTANCE**2 - first)
    )
    return float(np.hypot(hoop + LOOP_CURRENT * axial_field, LOOP_CURRENT * radial_field))


def loop_stress(width: float) -> float:
    """Stress of that force on the toroidal side of the winding pack, in Pa."""
    return loop_force(width) * PACK_RATIO / width


def test_the_mean_distance_is_the_mean_of_the_logarithm() -> None:
    # The two offsets between two points of a rectangle have the densities 2 (a - u) / a^2
    # and 2 (b - v) / b^2. In polar coordinates about the offset zero the logarithm is
    # integrated along the radius in closed form, and over the angle by Gauss's rule.
    width, other = PACK_WIDTH, PACK_WIDTH / PACK_RATIO
    corner = np.arctan2(other, width)
    nodes, weights = np.polynomial.legendre.leggauss(40)
    mean = 0.0
    for lower, upper in ((0.0, corner), (corner, 0.5 * np.pi)):
        angle = 0.5 * (upper - lower) * nodes + 0.5 * (upper + lower)
        cosine, sine = np.cos(angle), np.sin(angle)
        reach = np.minimum(width / cosine, other / sine)
        # The integral of s ln(s) (a - s cos)(b - s sin) over s from 0 to the reach.
        terms = [(width * other, 2), (-(width * sine + other * cosine), 3), (cosine * sine, 4)]
        inner = sum(
            factor * reach**power * (np.log(reach) / power - 1.0 / power**2)
            for factor, power in terms
        )
        mean += 0.5 * (upper - lower) * float(weights @ inner)
    mean *= 4.0 / (width * other) ** 2

    assert_allclose(mean_distance(PACK_WIDTH, PACK_RATIO), np.exp(mean), rtol=1e-12)


@pytest.fixture(scope="module")
def loop_reference(loops: Assembly) -> dict[str, jax.Array]:
    """The numbers of the two loops at their own size, with the winding pack above."""
    return coil_set_reference(
        loops, LOOP_VALUES, 1.0, PACK_WIDTH, PACK_RATIO, LOOP_CASE, LOOP_INSULATION
    )


def test_numbers_of_two_loops_are_their_closed_forms(loop_reference: dict[str, jax.Array]) -> None:
    # Both the force and the inductance fall by the logarithm of the mean distance, which
    # goes as the width: by mu_0 I^2 / (4 pi) along the radius, and by 2 mu_0.
    distance = mean_distance(PACK_WIDTH, PACK_RATIO)
    force = loop_force(PACK_WIDTH)
    hoop_slope = MU_0 * LOOP_CURRENT**2 / (4.0 * np.pi)
    parameter = 4.0 / (4.0 + LOOP_DISTANCE**2)
    factor = MU_0 * LOOP_CURRENT / (2.0 * np.pi * np.sqrt(4.0 + LOOP_DISTANCE**2))
    radial_force = hoop_slope * (np.log(8.0 / distance) - 1.0) + LOOP_CURRENT * factor * (
        ellipk(parameter) - ellipe(parameter)
    )
    assert_allclose(loop_reference["reference_peak_force_per_length"], force, rtol=1e-5)
    assert_allclose(loop_reference["reference_peak_force_per_length"], 5418.06, rtol=1e-5)
    assert_allclose(
        loop_reference["peak_force_slope"], -hoop_slope * radial_force / force**2, rtol=1e-5
    )
    assert_allclose(loop_reference["peak_force_slope"], -0.183989, rtol=1e-5)

    modulus = np.sqrt(parameter)
    mutual_inductance = MU_0 * (
        (2.0 / modulus - modulus) * ellipk(parameter) - 2.0 / modulus * ellipe(parameter)
    )
    inductance = 2.0 * (MU_0 * (np.log(8.0 / distance) - 2.0) + mutual_inductance)
    assert_allclose(loop_reference["reference_coil_set_inductance"], inductance, rtol=1e-3)
    assert_allclose(loop_reference["inductance_slope"], -2.0 * MU_0 / inductance, rtol=1e-3)


def loop_corrections(loops: Assembly) -> Corrections:
    """Corrections of the plant's force from the two loops, at the winding pack of a design."""
    return lambda design: coil_set_reference(
        loops,
        LOOP_VALUES,
        design["major_radius"],
        design["winding_pack_width"],
        design["winding_pack_ratio"],
        LOOP_CASE,
        LOOP_INSULATION,
    )


LOOP_WIDTHS = {"winding_pack_width": (0.01, 0.3)}
LOOP_START = {"winding_pack_width": 0.2}
LOOP_DESIGN = {"major_radius": 1.0, "coil_current": LOOP_CURRENT, "winding_pack_ratio": PACK_RATIO}
LOOP_MODELS: dict[str, ModelFunction] = {
    "peak_force_per_length": peak_force_per_length,
    "peak_winding_pack_stress": peak_winding_pack_stress,
}


def least_width(loops: Assembly) -> OptimizationResult:
    """The narrowest winding pack of the two loops with at most 0.2 MPa on its insulation."""
    return optimize_with_corrections(
        assemble(LOOP_MODELS),
        "winding_pack_width",
        LOOP_WIDTHS,
        corrections=loop_corrections(loops),
        fixed=LOOP_DESIGN,
        constraints=[at_most("peak_winding_pack_stress", 2.0e5)],
        start=LOOP_START,
    )


def free_optimum(corrections: Corrections) -> OptimizationResult:
    """The least of the width over 0.1 m plus the stress over 0.2 MPa, without a constraint."""
    models: dict[str, ModelFunction] = {
        **LOOP_MODELS,
        "total": lambda winding_pack_width, peak_winding_pack_stress: (
            winding_pack_width / 0.1 + peak_winding_pack_stress / 2.0e5
        ),
    }
    return optimize_with_corrections(
        assemble(models),
        "total",
        LOOP_WIDTHS,
        corrections=corrections,
        fixed=LOOP_DESIGN,
        start=LOOP_START,
    )


def test_least_width_for_a_stress_is_the_root_of_the_closed_form(loops: Assembly) -> None:
    result = least_width(loops)

    root = brentq(lambda width: loop_stress(width) - 2.0e5, 0.02, 0.2, xtol=1e-15)
    assert result.converged
    assert_allclose(result.values["winding_pack_width"], root, rtol=1e-5)
    assert_allclose(result.values["winding_pack_width"], 0.0431079, rtol=1e-5)


def test_free_optimum_is_where_the_derivative_of_the_closed_form_vanishes(
    loops: Assembly,
) -> None:
    def rate(width: float) -> float:
        step = 1e-6 * width
        change = (loop_stress(width + step) - loop_stress(width - step)) / (2.0 * step)
        return 1.0 / 0.1 + change / 2.0e5

    with_slope = loop_corrections(loops)
    result = free_optimum(with_slope)
    assert result.converged
    assert_allclose(
        result.values["winding_pack_width"], brentq(rate, 0.02, 0.2, xtol=1e-14), rtol=1e-5
    )
    assert_allclose(result.values["winding_pack_width"], 0.0686336, rtol=1e-5)

    # A force that is corrected in value and not in slope settles too, at 0.0634 m: where
    # w^2 = 0.1 m f(w) r / 0.2 MPa.
    without_slope = free_optimum(lambda design: {**with_slope(design), "peak_force_slope": 0.0})
    constant_force = brentq(
        lambda width: width**2 - 0.1 * loop_force(width) * PACK_RATIO / 2.0e5, 0.02, 0.2, xtol=1e-14
    )
    assert without_slope.converged
    assert_allclose(without_slope.values["winding_pack_width"], constant_force, rtol=1e-5)
    assert_allclose(constant_force, 0.0634, rtol=1e-3)


# ----------------------------------------------------------------------------------
# The gap between coaxial loops: the closed forms of section 21.2.
# ----------------------------------------------------------------------------------


def gap_of_the_plant(design: jax.Array, reference: Mapping[str, jax.Array]) -> jax.Array:
    """The gap between neighbouring coils by the plant's own models, in m.

    The design is the major radius, the width and the ratio of the winding pack and the
    thicknesses of its case and of its insulation.
    """
    radius, width, ratio, case, insulation = design
    return coil_coil_gap(
        radius,
        reference["reference_major_radius"],
        coil_thickness(width, case, insulation),
        coil_toroidal_thickness(width, ratio, case, insulation),
        reference["reference_coil_coil_distance"],
        reference["coil_coil_gap_radial_slope"],
        reference["coil_coil_gap_toroidal_slope"],
    )


def test_gap_of_two_loops_face_to_face_is_that_of_the_spacing_rule(
    loops: Assembly, loop_reference: dict[str, jax.Array]
) -> None:
    # The faces of the two boxes are parallel, 1.6 m less the side along the axis apart:
    # 0.04 m of winding pack and twice 0.012 m around it. Eq. (57) of Lion et al. (2021)
    # is exact here: the radial side does not enter, and the other one takes its length.
    design = jnp.asarray([1.0, PACK_WIDTH, PACK_RATIO, LOOP_CASE, LOOP_INSULATION])
    sharper = coil_set_reference(loops, {**LOOP_VALUES, "smoothing_length": 1.0e-5}, *design)
    assert_allclose(sharper["coil_coil_gap_radial_slope"], 0.0, rtol=0, atol=1e-8)
    assert_allclose(sharper["coil_coil_gap_toroidal_slope"], -1.0, rtol=1e-8)
    # The plan allowed 1e-8 at the smoothing length of these loops, 1e-4 m, which is not met:
    # the slopes are -3.2e-7 and -1 + 4.4e-7 there. A place of one face is beyond the end of
    # the pieces beside the nearest one, which are 7.2e-4 m to 8.5e-4 m further and so keep a
    # weight, and their gaps change with the sides (section 21.2 of docs/validation.md). The
    # 1e-5 below and the smoothing length of 1e-5 m above were set after that was seen.
    assert_allclose(loop_reference["coil_coil_gap_radial_slope"], 0.0, rtol=0, atol=1e-5)
    assert_allclose(loop_reference["coil_coil_gap_toroidal_slope"], -1.0, rtol=1e-5)

    gap = float(gap_of_the_plant(design, loop_reference))
    # Every place of the two faces is as close, so that the smooth minimum is below the
    # gap, by at most its length times the logarithm of the number of sampled gaps:
    # 1e-4 m * ln(4 * 3 * 64 * 64) = 1.08e-3 m.
    assert 0.0 <= LOOP_DISTANCE - 0.064 - gap <= 1.1e-3


# The circles of radius 1 m at a height of 1.0 m and of radius 1.5 m at 1.6 m, about the
# z axis: with their images, four coaxial loops, in the assembly of the two loops above. The
# nearest two are 0.5 m apart along the radius and 0.6 m along the axis.
FOUR_LOOP_VALUES: dict[str, ArrayLike] = {
    **LOOP_VALUES,
    "coil_set_coefficients": np.array(
        [
            [[0.0, 0.0, 1.0], [0.0, 1.0, 0.0], [1.0, 0.0, 0.0]],
            [[0.0, 0.0, 1.6], [0.0, 1.5, 0.0], [1.5, 0.0, 0.0]],
        ]
    ),
    "coil_currents": np.full(2, LOOP_CURRENT),
    "smoothing_length": 1.0e-8,
}
RADIAL_DISTANCE, AXIAL_DISTANCE = 0.5, 0.6
INNER_RADIUS, OUTER_RADIUS = 1.0, 1.5


def corner_gap(radial_side: float, axial_side: float) -> float:
    """Gap between two of the four loops as rings of given sides, in m, in closed form.

    The cross-sections of two coaxial rings are rectangles in the plane through the axis,
    with their sides along the radius and along the axis. While the rings overlap along
    neither, their nearest places are two corners.
    """
    return float(np.hypot(RADIAL_DISTANCE - radial_side, AXIAL_DISTANCE - axial_side))


def sampled_corner_gap(
    radial_side: float, axial_side: float, point_count: int
) -> tuple[float, float, float]:
    """Gap between the same two loops as a number of points samples them, in closed form.

    A winding pack stands as straight pieces, one about each point of its coil, which end in
    the planes midway between the points, and as the straight lines between the same places
    of neighbouring cross-sections (section 12.8 of ``docs/validation.md``). The outer face
    of a piece of the inner loop is a plane at ``1 m + side / 2`` from the axis, and the
    line between two inner corners of the outer loop is a chord of the circle of radius
    ``1.5 m - side / 2``. Half a step ``x = pi / point_count`` about the axis from a point,
    two pieces meet in an edge that is ``(1 m + side / 2) sec(x)`` from the axis, beyond the
    ring, and the middle of the chord is ``(1.5 m - side / 2) cos(x)`` from it, inside the
    ring. The two are nearest there, and the gap is the hypotenuse of that radial distance
    and of the axial one of ``corner_gap``.

    Returns the gap, in m, and its derivatives with respect to the radial and to the axial
    side.
    """
    cosine = np.cos(np.pi / point_count)
    radial = (OUTER_RADIUS - 0.5 * radial_side) * cosine - (
        INNER_RADIUS + 0.5 * radial_side
    ) / cosine
    axial = AXIAL_DISTANCE - axial_side
    gap = float(np.hypot(radial, axial))
    return gap, -0.5 * (cosine + 1.0 / cosine) * radial / gap, -axial / gap


def test_sampled_gap_is_below_that_of_the_corners_by_the_half_step_squared() -> None:
    # Rings of 0.1 m by 0.3 m have their nearest corners 0.4 m apart along the radius and
    # 0.3 m along the axis: a gap of 0.5 m, which falls by 0.4 / 0.5 of the radial side and
    # by 0.3 / 0.5 of the other. In powers of the half step x the radial distance of the
    # sampled loops is 0.4 m - 1.25 m x^2 - 0.158 m x^4, and their gap
    # 0.5 m - 1 m x^2 (1 - 0.44 x^2). It is 2.41e-3 m below that of the rings at 64 points,
    # which is x^2 less 1.1e-3 of it, and 6.02e-4 m at 128 points: the first over the second
    # is 4 less 8e-4 of it.
    assert_allclose(corner_gap(0.1, 0.3), 0.5, rtol=1e-14)
    gap, radial_slope, axial_slope = sampled_corner_gap(0.1, 0.3, 64)
    finer_gap, _, _ = sampled_corner_gap(0.1, 0.3, 128)

    assert_allclose(gap, 0.4975930, rtol=1e-6)
    assert_allclose(finer_gap, 0.4993978, rtol=1e-6)
    assert_allclose(0.5 - gap, (np.pi / 64) ** 2, rtol=2e-3)
    assert_allclose((0.5 - gap) / (0.5 - finer_gap), 4.0, rtol=2e-3)
    assert_allclose([radial_slope, axial_slope], [-0.7978155, -0.6029024], rtol=1e-6)
    # The slopes are those of the gap: central differences of it, with a step of 1e-5 m.
    step = 1.0e-5
    by_radial_side = (
        sampled_corner_gap(0.1 + step, 0.3, 64)[0] - sampled_corner_gap(0.1 - step, 0.3, 64)[0]
    )
    by_axial_side = (
        sampled_corner_gap(0.1, 0.3 + step, 64)[0] - sampled_corner_gap(0.1, 0.3 - step, 64)[0]
    )
    assert_allclose(
        [radial_slope, axial_slope],
        [by_radial_side / (2.0 * step), by_axial_side / (2.0 * step)],
        rtol=1e-8,
    )


def test_gap_of_four_loops_is_that_of_their_nearest_corners_as_sampled(loops: Assembly) -> None:
    # A winding pack of 0.08 m by 0.28 m inside 0.008 m of case and 0.002 m of insulation
    # is a box of 0.1 m by 0.3 m. The plan expected the gap of two rings, 0.5 m with slopes
    # of -0.8 and -0.6, to 1e-6, which is not met since the pieces and the lines of pull
    # request 127: they stand off a bent winding pack, so that the gap is 2.4e-3 m smaller
    # with 64 points (section 21.2 of docs/validation.md). The expected values below are
    # the closed form of what is sampled, and were set after that was seen. Sides that were
    # exchanged would give slopes of -0.6 and -0.8, and half a side in the place of a side a
    # gap of 0.64 m.
    design = jnp.asarray([1.0, 0.08, 0.08 / 0.28, 0.008, 0.002])
    reference = coil_set_reference(loops, FOUR_LOOP_VALUES, *design)
    gap, radial_slope, axial_slope = sampled_corner_gap(0.1, 0.3, 64)

    assert_allclose(gap_of_the_plant(design, reference), gap, rtol=1e-6)
    assert_allclose(reference["coil_coil_gap_radial_slope"], radial_slope, rtol=1e-6)
    assert_allclose(reference["coil_coil_gap_toroidal_slope"], axial_slope, rtol=1e-6)
    # The line gives 0.497593 + 0.797816 * 0.1 + 0.602902 * 0.3 = 0.758245 m for coils
    # without thickness, where the centre lines are hypot(0.5, 0.6) = 0.78 m apart.
    assert_allclose(
        reference["reference_coil_coil_distance"],
        gap - 0.1 * radial_slope - 0.3 * axial_slope,
        rtol=1e-6,
    )


def test_gap_of_four_loops_comes_four_times_nearer_to_their_corners_with_twice_the_points(
    loops: Assembly,
) -> None:
    # With 128 points the closed form of what is sampled is 0.499398 m, 6.02e-4 m below the
    # 0.5 m of the rings where 64 points are 2.41e-3 m below.
    design = jnp.asarray([1.0, 0.08, 0.08 / 0.28, 0.008, 0.002])
    reference = coil_set_reference(loops, FOUR_LOOP_VALUES, *design)
    finer_reference = coil_set_reference(two_loops_about_a_torus(128), FOUR_LOOP_VALUES, *design)
    gap = float(gap_of_the_plant(design, reference))
    finer_gap = float(gap_of_the_plant(design, finer_reference))

    assert_allclose(finer_gap, sampled_corner_gap(0.1, 0.3, 128)[0], rtol=1e-6)
    assert_allclose((0.5 - gap) / (0.5 - finer_gap), 4.0, rtol=2e-3)


def test_a_negative_case_takes_from_the_winding_pack_of_the_gap(loops: Assembly) -> None:
    # A winding pack of 0.12 m by 0.32 m inside a case of -0.012 m and an insulation of
    # 0.002 m is the box of 0.1 m by 0.3 m of the tests above: the two thicknesses enter as
    # their sum, which is not checked, and the three numbers are those of that box.
    reference = coil_set_reference(loops, FOUR_LOOP_VALUES, 1.0, 0.12, 0.12 / 0.32, -0.012, 0.002)
    gap, radial_slope, axial_slope = sampled_corner_gap(0.1, 0.3, 64)

    assert_allclose(reference["coil_coil_gap_radial_slope"], radial_slope, rtol=1e-6)
    assert_allclose(reference["coil_coil_gap_toroidal_slope"], axial_slope, rtol=1e-6)
    assert_allclose(
        reference["reference_coil_coil_distance"],
        gap - 0.1 * radial_slope - 0.3 * axial_slope,
        rtol=1e-6,
    )


def test_loop_finds_the_widest_winding_pack_that_leaves_a_gap(loops: Assembly) -> None:
    # Without case and insulation, and with a toroidal side 1.5 times the radial one, the
    # gap of two rings is hypot(0.5 - w, 0.6 - 1.5 w), which is 0.25 m at a width of 0.3 m:
    # the corners are then 0.2 m and 0.15 m apart. The plan expected that width to 1e-6,
    # which is not met since the pieces and the lines of pull request 127. The sampled gap
    # is 0.25 m at a width of 0.298590 m, the root of its closed form, which was set as the
    # expected value after that was seen.
    ratio = 1.0 / 1.5
    models: dict[str, ModelFunction] = {
        "coil_thickness": coil_thickness,
        "coil_toroidal_thickness": coil_toroidal_thickness,
        "coil_coil_gap": coil_coil_gap,
        "negative_width": lambda winding_pack_width: -winding_pack_width,
    }
    result = optimize_with_corrections(
        assemble(models),
        "negative_width",
        {"winding_pack_width": (0.05, 0.4)},
        corrections=lambda design: coil_set_reference(
            loops, FOUR_LOOP_VALUES, 1.0, design["winding_pack_width"], ratio, 0.0, 0.0
        ),
        fixed={
            "major_radius": 1.0,
            "winding_pack_ratio": ratio,
            "coil_case_thickness": 0.0,
            "winding_pack_insulation_thickness": 0.0,
        },
        constraints=[at_least("coil_coil_gap", 0.25)],
        start={"winding_pack_width": 0.1},
    )
    widest = brentq(
        lambda width: sampled_corner_gap(width, 1.5 * width, 64)[0] - 0.25, 0.05, 0.4, xtol=1e-14
    )

    assert_allclose(corner_gap(0.3, 0.45), 0.25, rtol=1e-14)
    assert_allclose(widest, 0.2985904, rtol=1e-6)
    assert result.converged
    assert_allclose(result.values["winding_pack_width"], widest, rtol=1e-6)


# ----------------------------------------------------------------------------------
# Eighteen coils and a plant around them: section 20.2 and the last optimum of 20.3.
# ----------------------------------------------------------------------------------

FIELD_PERIODS = 3
BOUNDARY: FloatArray = np.array(
    [[[0.0, 0.0], [1.0, 0.0], [0.06, 0.06]], [[0.0, 0.0], [0.16, 0.16], [0.03, -0.03]]]
)


def three_coils(toroidal_sines: Sequence[float], toroidal_cosines: Sequence[float]) -> FloatArray:
    """The coils of half a field period, with the harmonics of order 2 around the z axis, in m."""
    return np.stack(
        [
            np.array(
                [
                    [1.02, 0.0, 0.0],
                    [0.0, 0.0, 0.396],
                    [0.36, 0.0, 0.0],
                    [0.0, toroidal_sine, 0.0],
                    [radial_cosine, toroidal_cosine, 0.0],
                ]
            )
            # From the radial, the toroidal and the vertical direction to x, y and z.
            @ np.array(
                [[np.cos(angle), np.sin(angle), 0], [-np.sin(angle), np.cos(angle), 0], [0, 0, 1]]
            )
            for angle, radial_cosine, toroidal_sine, toroidal_cosine in zip(
                (np.arange(3) + 0.5) * np.pi / 9.0,
                (0.010, -0.005, 0.0),
                toroidal_sines,
                toroidal_cosines,
                strict=True,
            )
        ]
    )


COILS = three_coils((0.08, 0.0, -0.08), (0.05, 0.1, 0.05))
# The first coils that the plant was compared with. Their field has no magnetic axis.
COILS_WITHOUT_AN_AXIS = three_coils((0.03, -0.02, 0.01), (-0.01, 0.02, -0.03))
CURRENTS: FloatArray = np.full(3, 1.0e5)
COIL_VALUES: dict[str, ArrayLike] = {
    "coil_set_coefficients": COILS,
    "coil_currents": CURRENTS,
    "winding_pack_rotation": 0.0,
    "tape_width": 0.004,
    "smoothing_length": 1.0e-4,
    "smoothing_force_per_length": 1.0,
    "smoothing_field_strength": 1.0e-4,
    "smoothing_strain": 1.0e-6,
}
# The results of the coil set that the plant models, and its field on the axis.
COMPARED = (
    "magnetic_field_strength",
    "peak_coil_field",
    "peak_force_per_length",
    "coil_set_inductance",
    "coil_plasma_distance",
)
DESIGN_RADIUS = 16.0
DESIGN_FIELD = 5.0
# The current that a design around coils without an axis is given in the place of its field:
# eighteen of them give 5 T on a circle of 16 m, 22 MA in each.
DESIGN_CURRENT = 2.2e7
DESIGN_WIDTH = 0.8
DESIGN_RATIO = 1.3
# The case and the insulation around the winding pack of the design, in m: those of the plant
# below.
DESIGN_CASE = 0.06
DESIGN_INSULATION = 0.018
# The other winding packs that the plant is compared at: the width over that of the design, and
# the ratio.
OTHER_PACKS = (
    *((factor, DESIGN_RATIO) for factor in (0.5, 0.7, 1.4, 1.8)),
    *((1.0, ratio) for ratio in (0.5, 0.8, 2.0, 3.0)),
)


def coils_about(boundary: ArrayLike) -> Assembly:
    """The assembly of three coils in half of one of three field periods."""
    return stellarator_coils(FIELD_PERIODS, 64, 5, boundary, 24, 12)


@pytest.fixture(scope="module")
def coils() -> Assembly:
    """The coils about the boundary of section 20.2."""
    return coils_about(BOUNDARY)


def reference_of(coils: Assembly, coil_set: FloatArray) -> dict[str, jax.Array]:
    """The numbers of a coil set at the winding pack of the design of section 20.2."""
    values = {**COIL_VALUES, "coil_set_coefficients": coil_set}
    return coil_set_reference(
        coils, values, DESIGN_RADIUS, DESIGN_WIDTH, DESIGN_RATIO, DESIGN_CASE, DESIGN_INSULATION
    )


@pytest.fixture(scope="module")
def reference(coils: Assembly) -> dict[str, jax.Array]:
    """The numbers of the coils of that design, whose field has a magnetic axis."""
    return reference_of(coils, COILS)


@pytest.fixture(scope="module")
def reference_without_an_axis(coils: Assembly) -> dict[str, jax.Array]:
    """The numbers of the coils whose field has no magnetic axis."""
    return reference_of(coils, COILS_WITHOUT_AN_AXIS)


def plant_loads(
    current: jax.Array, sizes: Sequence[jax.Array], reference: Mapping[str, jax.Array]
) -> jax.Array:
    """The compared results of the plant's own models but for the field strength, in SI units.

    The sizes of the design are the major and the minor radius and the width and the ratio of
    the winding pack, and the current is that of a coil.
    """
    radius, minor_radius, width, ratio = sizes
    size = (reference["reference_major_radius"], reference["reference_winding_pack_width"])
    coil_radius = reference["reference_coil_minor_radius"]
    pack_ratio = reference["reference_winding_pack_ratio"]
    return jnp.stack(
        [
            peak_coil_field(
                current,
                reference["coil_count"],
                radius,
                width,
                ratio,
                size[0],
                reference["reference_coil_major_radius"],
                coil_radius,
                pack_ratio,
                reference["peak_field_offset"],
                reference["peak_field_slope"],
                reference["peak_field_ratio_exponent"],
            ),
            peak_force_per_length(
                current,
                radius,
                width,
                ratio,
                reference["reference_coil_current"],
                *size,
                pack_ratio,
                reference["reference_peak_force_per_length"],
                reference["peak_force_slope"],
            ),
            coil_set_inductance(
                radius,
                coil_radius * radius / size[0],
                width,
                ratio,
                size[0],
                coil_radius,
                size[1],
                pack_ratio,
                reference["reference_coil_set_inductance"],
                reference["inductance_slope"],
            ),
            coil_plasma_distance(
                radius,
                minor_radius,
                size[0],
                reference["reference_minor_radius"],
                reference["reference_coil_plasma_distance"],
                reference["coil_plasma_distance_slope"],
            ),
        ]
    )


def plant_magnets(design: jax.Array, reference: Mapping[str, jax.Array]) -> jax.Array:
    """The compared results of the plant's own models at a design, in SI units.

    The design is the field strength, the major and the minor radius and the width and the
    ratio of the winding pack.
    """
    field, *sizes = design
    current = coil_current(
        field,
        sizes[0],
        reference["reference_coil_current"],
        reference["reference_magnetic_field_strength"],
        reference["reference_major_radius"],
    )
    return jnp.concatenate([field[None], plant_loads(current, sizes, reference)])


def coils_at(
    coil_set: FloatArray,
    current_ratio: jax.Array,
    sizes: Sequence[jax.Array],
    reference: Mapping[str, jax.Array],
) -> jax.Array:
    """The compared results of coils written out at the sizes of a design, in SI units.

    Their currents are multiplied by a factor. The centre line of the boundary follows the
    major radius, and the other terms of its series the minor radius.
    """
    radius, minor_radius, width, ratio = sizes
    size_ratio = radius / reference["reference_major_radius"]
    boundary = jnp.asarray(BOUNDARY) * jnp.stack(
        [size_ratio, minor_radius / reference["reference_minor_radius"]]
    ).reshape(2, 1, 1)
    quantities = coils_about(boundary).evaluate(
        {
            **COIL_VALUES,
            "coil_set_coefficients": coil_set * size_ratio,
            "coil_currents": CURRENTS * current_ratio,
            "winding_pack_width": width,
            "winding_pack_ratio": ratio,
            "smoothing_length": 1.0e-4 * size_ratio,
            "smoothing_force_per_length": current_ratio**2 / size_ratio,
            "smoothing_field_strength": 1.0e-4 * current_ratio / size_ratio,
        }
    )
    return jnp.stack([quantities[name] for name in COMPARED])


def written_out_coils(design: jax.Array, reference: Mapping[str, jax.Array]) -> jax.Array:
    """The same results of the coils written out at the size and the field of a design."""
    field, *sizes = design
    size_ratio = sizes[0] / reference["reference_major_radius"]
    current_ratio = field / reference["reference_magnetic_field_strength"] * size_ratio
    return coils_at(COILS, current_ratio, sizes, reference)


def design_point(reference: Mapping[str, jax.Array]) -> jax.Array:
    """The design of section 20.2, with the minor radius of the boundary at its size."""
    size_ratio = DESIGN_RADIUS / reference["reference_major_radius"]
    minor_radius = reference["reference_minor_radius"] * size_ratio
    return jnp.stack(
        [
            jnp.asarray(value)
            for value in (DESIGN_FIELD, DESIGN_RADIUS, minor_radius, DESIGN_WIDTH, DESIGN_RATIO)
        ]
    )


def test_plant_has_the_values_and_the_derivatives_of_its_coils_at_the_design(
    reference: dict[str, jax.Array],
) -> None:
    design = design_point(reference)

    def with_slopes(results: Callable[..., jax.Array]) -> tuple[FloatArray, FloatArray]:
        compiled = jax.jit(lambda point: (results(point, reference), results(point, reference)))
        slopes, value = jax.jacfwd(compiled, has_aux=True)(design)
        return np.asarray(value), np.asarray(slopes)

    plant_value, plant_slopes = with_slopes(plant_magnets)
    coil_value, coil_slopes = with_slopes(written_out_coils)
    assert_allclose(plant_value, coil_value, rtol=1e-10)
    # Each derivative times the variable over the value: an exponent.
    scale = np.asarray(design) / coil_value[:, None]
    assert_allclose(plant_slopes * scale, coil_slopes * scale, rtol=0, atol=1e-10)
    # They are not trivial: the width, for one, changes three of the five results.
    assert np.all(np.abs((coil_slopes * scale)[1:4, 3]) > 0.01)


def loads_with_pack(
    coil_set: FloatArray, reference: Mapping[str, jax.Array], width_factor: float, ratio: float
) -> tuple[jax.Array, jax.Array]:
    """The results of `plant_loads` and those of the coils, with another winding pack.

    The design is otherwise that of section 20.2, but for a current in the place of its field
    strength, so that the coils need no axis.
    """
    sizes = tuple(design_point(reference).at[3].mul(width_factor).at[4].set(ratio)[1:])
    current = jnp.asarray(DESIGN_CURRENT)
    current_ratio = current / reference["reference_coil_current"]
    of_the_coils = coils_at(coil_set, current_ratio, sizes, reference)
    return plant_loads(current, sizes, reference), of_the_coils[1:]


@pytest.mark.parametrize(("width_factor", "ratio"), OTHER_PACKS)
def test_plant_with_one_calibration_holds_at_other_winding_packs(
    reference_without_an_axis: dict[str, jax.Array], width_factor: float, ratio: float
) -> None:
    # The tolerances are those of these coils.
    plant_value, coil_value = loads_with_pack(
        COILS_WITHOUT_AN_AXIS, reference_without_an_axis, width_factor, ratio
    )

    for index, tolerance in enumerate((0.015, 1e-4, 1e-3)):
        assert_allclose(
            plant_value[index], coil_value[index], rtol=tolerance, err_msg=COMPARED[index + 1]
        )


def test_coils_without_an_axis_give_every_number_but_the_field_strength(
    reference_without_an_axis: dict[str, jax.Array],
) -> None:
    not_finite = [
        name for name, value in reference_without_an_axis.items() if not np.isfinite(value)
    ]

    assert not_finite == ["reference_magnetic_field_strength"]


def gap_of_written_out_coils(
    coil_set: FloatArray, reference: Mapping[str, jax.Array]
) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """The gap between the coils of a set written out at the size of a design, compiled.

    The function returned takes the design of `gap_of_the_plant` and a smoothing length in m,
    and gives ``coil_coil_clearance`` in m for a winding pack with the sides of the box that
    the winding pack of the design makes inside its case and its insulation.
    """
    assembly = coils_about(BOUNDARY)

    def gap(design: jax.Array, smoothing_length: jax.Array) -> jax.Array:
        radius, width, ratio, case, insulation = design
        cover = 2.0 * (case + insulation)
        quantities = assembly.evaluate(
            {
                **COIL_VALUES,
                "coil_set_coefficients": coil_set * radius / reference["reference_major_radius"],
                "winding_pack_width": width + cover,
                "winding_pack_ratio": (width + cover) / (width / ratio + cover),
                "smoothing_length": smoothing_length,
            }
        )
        return quantities["coil_coil_clearance"]

    return jax.jit(gap)


def smoothing_length_at_the_design(reference: Mapping[str, jax.Array]) -> jax.Array:
    """The smoothing length of the coils, enlarged with them to the size of the design, in m."""
    return 1.0e-4 * DESIGN_RADIUS / reference["reference_major_radius"]


def test_plant_has_the_gap_of_its_coils_and_its_derivatives_at_the_design(
    reference: dict[str, jax.Array],
) -> None:
    design = jnp.asarray(
        [DESIGN_RADIUS, DESIGN_WIDTH, DESIGN_RATIO, DESIGN_CASE, DESIGN_INSULATION]
    )
    length = smoothing_length_at_the_design(reference)
    of_the_coils = gap_of_written_out_coils(COILS, reference)

    coil_value = float(of_the_coils(design, length))
    coil_slopes = np.array(jax.jacfwd(of_the_coils)(design, length))
    # The smoothing length is enlarged with the coils, so that the derivative with respect to
    # the major radius has a term of it. JAX gives `nan` for the derivative of a gap between
    # coils with respect to its smoothing length (issue 112): the term is taken from
    # differences, to the fourth order of a step of 0.3% of the length.
    step = 3.0e-3 * length
    by_length = (
        of_the_coils(design, length - 2.0 * step)
        - 8.0 * of_the_coils(design, length - step)
        + 8.0 * of_the_coils(design, length + step)
        - of_the_coils(design, length + 2.0 * step)
    ) / (12.0 * step)
    coil_slopes[0] += float(by_length * length / DESIGN_RADIUS)

    plant_value = float(gap_of_the_plant(design, reference))
    plant_slopes = np.asarray(jax.jacfwd(gap_of_the_plant)(design, reference))
    assert_allclose(plant_value, coil_value, rtol=1e-10)
    # Each derivative times the variable over the value: an exponent.
    scale = np.asarray(design) / coil_value
    assert_allclose(plant_slopes * scale, coil_slopes * scale, rtol=0, atol=1e-10)
    # They are not trivial: each of the five changes the gap.
    assert np.all(np.abs(coil_slopes * scale) > 0.01)


@pytest.fixture(scope="module")
def gap_without_an_axis(
    reference_without_an_axis: dict[str, jax.Array],
) -> Callable[[jax.Array, jax.Array], jax.Array]:
    """The gap between the coils without an axis at the size of a design, compiled once."""
    return gap_of_written_out_coils(COILS_WITHOUT_AN_AXIS, reference_without_an_axis)


@pytest.mark.parametrize(("width_factor", "ratio"), OTHER_PACKS)
def test_gap_of_the_plant_with_one_calibration_holds_at_other_winding_packs(
    reference_without_an_axis: dict[str, jax.Array],
    gap_without_an_axis: Callable[[jax.Array, jax.Array], jax.Array],
    width_factor: float,
    ratio: float,
) -> None:
    design = jnp.asarray(
        [DESIGN_RADIUS, width_factor * DESIGN_WIDTH, ratio, DESIGN_CASE, DESIGN_INSULATION]
    )

    coil_value = gap_without_an_axis(
        design, smoothing_length_at_the_design(reference_without_an_axis)
    )
    plant_value = gap_of_the_plant(design, reference_without_an_axis)
    # Within 2 cm at the size of the design, where the gap is of the order of a metre.
    assert_allclose(plant_value, coil_value, rtol=0, atol=0.02)


def test_numbers_do_not_depend_on_the_size_of_the_design(
    coils: Assembly, reference: dict[str, jax.Array]
) -> None:
    # A design enlarged as a whole, with its winding pack, has the winding pack of the same
    # reference point. And names that are no input of the coils are ignored, as are the
    # sides of a winding pack among the values.
    values = {**COIL_VALUES, "winding_pack_width": 3.0, "winding_pack_ratio": 7.0, "net_power": 1.0}
    enlarged = coil_set_reference(
        coils,
        values,
        2.5 * DESIGN_RADIUS,
        2.5 * DESIGN_WIDTH,
        DESIGN_RATIO,
        2.5 * DESIGN_CASE,
        2.5 * DESIGN_INSULATION,
    )

    assert set(enlarged) == set(reference)
    assert len(reference) == 22
    for name, value in reference.items():
        assert value.shape == ()
        assert value.dtype == jnp.float64
        assert_allclose(enlarged[name], value, rtol=1e-11, err_msg=name)


def test_numbers_can_be_compiled_and_differentiated(coils: Assembly) -> None:
    def stress_number(width: jax.Array) -> jax.Array:
        numbers = coil_set_reference(
            coils, COIL_VALUES, DESIGN_RADIUS, width, DESIGN_RATIO, DESIGN_CASE, DESIGN_INSULATION
        )
        return numbers["reference_peak_force_per_length"] * numbers["peak_force_slope"]

    width, step = jnp.asarray(DESIGN_WIDTH), 1.0e-4
    compiled = jax.jit(jax.value_and_grad(stress_number))
    value, slope = compiled(width)
    assert_allclose(value, stress_number(width), rtol=1e-12)
    difference = (compiled(width + step)[0] - compiled(width - step)[0]) / (2.0 * step)
    assert_allclose(slope, difference, rtol=1e-5)


def test_coils_without_a_quantity_or_a_value_raise(loops: Assembly) -> None:
    no_flux = assemble({"coil_current": lambda winding_pack_width: winding_pack_width})
    with pytest.raises(ValueError, match="do not have: winding_pack_ratio, coil_count, major_"):
        coil_set_reference(no_flux, {}, 1.0, 0.1, 1.0, 0.0, 0.0)
    without_currents = {
        name: value for name, value in LOOP_VALUES.items() if name != "coil_currents"
    }
    with pytest.raises(ValueError, match="missing inputs: coil_currents"):
        coil_set_reference(loops, without_currents, 1.0, 0.1, 1.0, 0.0, 0.0)


MEGAWATT = 1.0e6
# The inputs of a design that the numbers of a coil set are taken at.
PACK = (
    "major_radius",
    "winding_pack_width",
    "winding_pack_ratio",
    "coil_case_thickness",
    "winding_pack_insulation_thickness",
)
# The mapping `design` of ``examples/net_electric_power_sensitivities.ipynb`` without what
# the coil set gives, with the changes that section 20.3 lists. The densities and the
# temperature of the ions are models below.
PLANT_DESIGN: dict[str, ArrayLike] = {
    "major_radius": DESIGN_RADIUS,
    "magnetic_field_strength": 5.5,
    "rotational_transform": 0.9,
    "confinement_enhancement": 1.22,
    "core_electron_density": 2.872e20,
    "core_electron_temperature": 15.70 * KEV,
    "density_peaking": 0.35,
    "temperature_peaking": 1.2,
    "effective_charge": 1.225,
    "alpha_heating_fraction": 0.95,
    "auxiliary_heating_power": 0.0,
    "installed_heating_power": 50.0 * MEGAWATT,
    "winding_pack_width": DESIGN_WIDTH,
    "winding_pack_ratio": 1.2,
    "superconductor_fraction": 0.25,
    "conductor_temperature": 4.2,
    "conductor_strain": -0.0025,
    "coil_case_thickness": DESIGN_CASE,
    "winding_pack_insulation_thickness": DESIGN_INSULATION,
    "conductor_current": 180.0e3,
    "dump_voltage": 3.0e3,
    "quench_detection_time": 3.0,
    "hot_spot_temperature_limit": 150.0,
    "copper_fraction": 0.341,
    "helium_fraction": 0.212,
    "residual_resistivity_ratio": 100.0,
    "scrape_off_thickness": 0.15,
    "first_wall_thickness": 0.022,
    "blanket_thickness": 0.45,
    "shield_thickness": 0.65,
    "vessel_thickness": 0.2,
    "vessel_coil_gap": 0.025,
    "wall_load_peaking": 1.6,
    "full_power_time": 30.0 * YEAR,
    "blanket_energy_multiplication": 1.18,
    "coolant_pumping_fraction": 0.057,
    "thermal_efficiency": 0.4,
    "heating_efficiency": 0.7,
    "cryogenic_heat_load": 2.12e5,
    "cryogenic_efficiency": 0.13,
    "base_electric_power": 169.0 * MEGAWATT,
    "plant_availability": 0.75,
    "blanket_fluence_limit": 15.0e6 * YEAR,
    "fixed_charge_rate": 0.078 / YEAR,
    "capitalization_factor": 1.06,
    "construction_time": 6.0 * YEAR,
}
PLANT_LIMITS: dict[str, tuple[float, float]] = {
    "core_electron_density": (1.0e20, 5.0e20),
    "core_electron_temperature": (8.0 * KEV, 25.0 * KEV),
    "magnetic_field_strength": (3.0, 9.0),
    "winding_pack_width": (0.3, 1.8),
    "winding_pack_ratio": (0.2, 6.0),
    "major_radius": (10.0, 25.0),
}
PLANT_CONSTRAINTS = (
    at_most("plasma_beta", 0.05),
    at_most("required_heating_power", "auxiliary_heating_power"),
    at_least("coil_plasma_distance", "required_coil_distance"),
    at_most("critical_current_fraction", 0.7),
    at_most("peak_winding_pack_stress", 150.0e6),
    at_most("neutron_wall_load", 4.0 * MEGAWATT),
    at_most("coil_neutron_fluence", 1.0e22),
    at_most("toroidal_width", 0.75),
    at_least("net_electric_power", 1000.0 * MEGAWATT),
)
# What the notebook has in fixed ratios, the aspect ratio of the boundary, and two
# quantities that a constraint takes.
PLANT_MODELS: dict[str, ModelFunction] = {
    "core_ion_density": lambda core_electron_density: 2.584 / 2.872 * core_electron_density,
    "core_deuterium_density": lambda core_electron_density: 1.148 / 2.872 * core_electron_density,
    "core_tritium_density": lambda core_electron_density: 1.148 / 2.872 * core_electron_density,
    "core_ion_temperature": lambda core_electron_temperature: (
        14.92 / 15.70 * core_electron_temperature
    ),
    "minor_radius": lambda major_radius, reference_major_radius, reference_minor_radius: (
        major_radius * reference_minor_radius / reference_major_radius
    ),
    "critical_current_fraction": lambda superconductor_current_density, critical_current_density: (
        superconductor_current_density / critical_current_density
    ),
    "toroidal_width": lambda winding_pack_width, winding_pack_ratio: (
        winding_pack_width / winding_pack_ratio
    ),
}


def coils_in_the_plant(
    coils: Assembly, coil_values: Mapping[str, ArrayLike]
) -> dict[str, ModelFunction]:
    """Models with the results of the coils themselves, at the size and the current of a design.

    They take the place of `peak_coil_field`, `peak_force_per_length` and
    `coil_set_inductance` in a plant that has the other numbers of the coils.
    """

    def at_the_size_of_the_coils(
        name: str, major_radius: jax.Array, width: jax.Array, ratio: jax.Array, size: jax.Array
    ) -> jax.Array:
        pack = {"winding_pack_width": width * size / major_radius, "winding_pack_ratio": ratio}
        return coils.evaluate({**coil_values, **pack})[name]

    def field(
        coil_current: jax.Array,
        major_radius: jax.Array,
        winding_pack_width: jax.Array,
        winding_pack_ratio: jax.Array,
        reference_coil_current: jax.Array,
        reference_major_radius: jax.Array,
    ) -> jax.Array:
        pack = (winding_pack_width, winding_pack_ratio, reference_major_radius)
        value = at_the_size_of_the_coils("peak_coil_field", major_radius, *pack)
        return value * coil_current / reference_coil_current * reference_major_radius / major_radius

    def force(
        coil_current: jax.Array,
        major_radius: jax.Array,
        winding_pack_width: jax.Array,
        winding_pack_ratio: jax.Array,
        reference_coil_current: jax.Array,
        reference_major_radius: jax.Array,
    ) -> jax.Array:
        pack = (winding_pack_width, winding_pack_ratio, reference_major_radius)
        value = at_the_size_of_the_coils("peak_force_per_length", major_radius, *pack)
        current_ratio = coil_current / reference_coil_current
        return value * current_ratio**2 * reference_major_radius / major_radius

    def inductance(
        major_radius: jax.Array,
        winding_pack_width: jax.Array,
        winding_pack_ratio: jax.Array,
        reference_major_radius: jax.Array,
    ) -> jax.Array:
        pack = (winding_pack_width, winding_pack_ratio, reference_major_radius)
        value = at_the_size_of_the_coils("coil_set_inductance", major_radius, *pack)
        return value * major_radius / reference_major_radius

    return {
        "peak_coil_field": field,
        "peak_force_per_length": force,
        "coil_set_inductance": inductance,
    }


def best_plant(
    coils: Assembly,
    coil_values: Mapping[str, ArrayLike],
    design: Mapping[str, ArrayLike],
    variables: Mapping[str, tuple[float, float]],
    constraints: Sequence[Constraint],
    start: Mapping[str, ArrayLike] | None = None,
) -> OptimizationResult:
    """The plant with the cheapest electricity around a coil set, by the loop."""
    plant = stellarator_plant(PLANT_MODELS)
    return optimize_with_corrections(
        plant,
        "cost_of_electricity",
        variables,
        corrections=lambda point: coil_set_reference(
            coils,
            coil_values,
            point["major_radius"],
            point["winding_pack_width"],
            point["winding_pack_ratio"],
            point["coil_case_thickness"],
            point["winding_pack_insulation_thickness"],
        ),
        fixed={name: value for name, value in design.items() if name not in variables},
        constraints=constraints,
        start={name: design[name] for name in variables} if start is None else start,
    )


def best_plant_with_its_coils(
    coils: Assembly,
    coil_values: Mapping[str, ArrayLike],
    design: Mapping[str, ArrayLike],
    variables: Mapping[str, tuple[float, float]],
    constraints: Sequence[Constraint],
) -> OptimizationResult:
    """The same optimum by `optimize` alone, with the results of the coils in the plant."""
    plant = stellarator_plant({**PLANT_MODELS, **coils_in_the_plant(coils, coil_values)})
    given = {**design, **coil_set_reference(coils, coil_values, *(design[name] for name in PACK))}
    return optimize(
        plant,
        "cost_of_electricity",
        variables,
        fixed={name: given[name] for name in plant.inputs if name not in variables},
        constraints=constraints,
        start={name: design[name] for name in variables},
    )


@pytest.fixture(scope="module")
def plant_by_the_loop(coils: Assembly) -> OptimizationResult:
    """The cheapest plant around the eighteen coils, found by the loop."""
    return best_plant(coils, COIL_VALUES, PLANT_DESIGN, PLANT_LIMITS, PLANT_CONSTRAINTS)


def test_loop_ends_at_the_optimum_of_the_plant_that_has_its_coils_in_it(
    coils: Assembly, plant_by_the_loop: OptimizationResult
) -> None:
    direct = best_plant_with_its_coils(
        coils, COIL_VALUES, PLANT_DESIGN, PLANT_LIMITS, PLANT_CONSTRAINTS
    )

    assert plant_by_the_loop.converged
    assert direct.converged
    for name, (lower, upper) in PLANT_LIMITS.items():
        span = upper - lower
        assert_allclose(
            plant_by_the_loop.values[name] / span,
            direct.values[name] / span,
            rtol=0,
            atol=1e-6,
            err_msg=name,
        )
        # Every variable is free: none has ended on a limit of its own.
        assert lower < float(direct.values[name]) < upper
    cost = float(direct.values["cost_of_electricity"])
    assert_allclose(plant_by_the_loop.values["cost_of_electricity"], cost, rtol=1e-9)
    # Five of the nine constraints hold the optimum, each with a multiplier of its own.
    multipliers = np.array(direct.multipliers)
    assert np.count_nonzero(multipliers) == 5
    assert_allclose(plant_by_the_loop.multipliers, multipliers, rtol=1e-5, atol=0.0)


def test_loop_takes_the_numbers_of_the_coils_at_the_design_where_it_ends(
    coils: Assembly, plant_by_the_loop: OptimizationResult
) -> None:
    values = plant_by_the_loop.values
    at_the_end = coil_set_reference(coils, COIL_VALUES, *(values[name] for name in PACK))

    for name, value in at_the_end.items():
        assert_allclose(values[name], value, rtol=1e-6, err_msg=name)


# ----------------------------------------------------------------------------------
# The loop on models that are made up: how it starts, how it ends and what it refuses.
# ----------------------------------------------------------------------------------

# The square of the distance from a point that the corrections give.
PARABOLA = assemble({"total": lambda x, point: jnp.sum((x - point) ** 2)})
UNIT_LIMITS = {"x": (-1.0, 1.0)}


def test_first_design_is_the_start_or_the_middle_of_the_limits() -> None:
    designs: list[dict[str, FloatArray]] = []

    def half_way(design: Mapping[str, ArrayLike]) -> dict[str, ArrayLike]:
        designs.append({name: np.array(value) for name, value in design.items()})
        return {"point": 0.5 * np.asarray(design["x"]) + np.asarray(design["shift"])}

    # A name that is no input of the assembly, such as `shift`, cannot be fixed, so the
    # corrections see what the models take and no more.
    assembly = assemble({"total": lambda x, point, shift: jnp.sum((x - point) ** 2) + 0.0 * shift})
    limits = {"x": (np.array([0.0, 2.0, 1.0]), np.array([1.0, 2.0, 3.0]))}
    optimize_with_corrections(
        assembly, "total", limits, corrections=half_way, fixed={"shift": 0.7}, pass_limit=1
    )
    optimize_with_corrections(
        assembly,
        "total",
        limits,
        corrections=half_way,
        fixed={"shift": 0.7, "point": 9.0},
        start={"x": np.array([0.25, 2.0, 1.5])},
        pass_limit=1,
    )

    assert [set(design) for design in designs] == [{"x", "shift"}, {"x", "shift", "point"}]
    assert_allclose(designs[0]["x"], [0.5, 2.0, 2.0], rtol=1e-15)
    assert_allclose(designs[1]["x"], [0.25, 2.0, 1.5], rtol=1e-15)


def test_loop_settles_at_the_fixed_point_of_the_corrections() -> None:
    # Each pass puts x on the point, x / 2 + 0.2, whose fixed point is 0.4. The entry that
    # equal limits hold is no variable and does not keep the loop from settling. A name that
    # is no input is ignored, and a value of `fixed` is replaced.
    result = optimize_with_corrections(
        PARABOLA,
        "total",
        {"x": (np.array([-1.0, 5.0]), np.array([1.0, 5.0]))},
        corrections=lambda design: {
            "point": np.asarray(design["x"]) * np.array([0.5, 1.0]) + 0.2,
            "other": 1.0,
        },
        fixed={"point": 3.0},
        pass_limit=40,
    )

    assert result.converged
    assert_allclose(result.values["x"], [0.4, 5.0], rtol=1e-6)
    # From zero the distance from 0.4 halves at each pass, and the move of a pass is that
    # distance over the 2 between the limits: 0.1 * 2^(1 - k) is first below 1e-7 at k = 21.
    assert "pass 21," in result.message


def test_loop_that_does_not_settle_is_not_converged() -> None:
    # The point is on the other side each time: x goes from the limit at 1 to the constraint
    # at -0.5 and back for ever. The third pass ends on the constraint, which has a
    # multiplier there for `optimize` and none for a loop that has not settled.
    def opposite(design: Mapping[str, ArrayLike]) -> dict[str, ArrayLike]:
        return {"point": -3.0 * np.asarray(design["x"])}

    result = optimize_with_corrections(
        PARABOLA,
        "total",
        UNIT_LIMITS,
        corrections=opposite,
        constraints=[at_most("x", 5.0), at_least("x", -0.5)],
        start={"x": 1.0},
        pass_limit=3,
    )

    assert not result.converged
    assert "pass 3, which moved a variable by at most 7.5e-01" in result.message
    assert_allclose(result.values["x"], -0.5, rtol=1e-6)
    assert result.multipliers == (0.0, 0.0)
    assert result.multiplier_ranges == ((0.0, 0.0), (0.0, 0.0))


def test_at_least_one_pass_is_made_and_one_pass_that_moves_is_not_converged() -> None:
    for pass_limit in (-1, 0, 1):
        result = optimize_with_corrections(
            PARABOLA,
            "total",
            UNIT_LIMITS,
            corrections=lambda _: {"point": 0.25},
            pass_limit=pass_limit,
        )
        assert_allclose(result.values["x"], 0.25, rtol=1e-7)
        assert "pass 1," in result.message
        assert not result.converged


def test_iterations_are_counted_over_the_passes() -> None:
    first = optimize(PARABOLA, "total", UNIT_LIMITS, fixed={"point": 0.25})
    second = optimize(
        PARABOLA, "total", UNIT_LIMITS, fixed={"point": 0.25}, start={"x": first.values["x"]}
    )
    result = optimize_with_corrections(
        PARABOLA, "total", UNIT_LIMITS, corrections=lambda _: {"point": 0.25}
    )

    assert result.converged
    assert first.iteration_count > 0
    assert result.iteration_count == first.iteration_count + second.iteration_count


def test_iteration_limit_holds_for_each_pass() -> None:
    result = optimize_with_corrections(
        PARABOLA,
        "total",
        UNIT_LIMITS,
        corrections=lambda _: {"point": 0.25},
        start={"x": 0.5},
        iteration_limit=0,
    )

    # No iteration leaves the design where it is, which ends the passes without an optimum.
    assert not result.converged
    assert result.iteration_count == 0
    assert_allclose(result.values["x"], 0.5, rtol=1e-15)


def test_optimum_on_a_limit_starts_the_next_pass_within_the_limits() -> None:
    # 0.3 + (0.9 - 0.3) is above 0.9 in floating point, and `optimize` refuses a start that
    # is outside the limits.
    lower, upper = 0.3, 0.9
    assert lower + (upper - lower) > upper
    result = optimize_with_corrections(
        PARABOLA,
        "total",
        {"x": (lower, upper)},
        corrections=lambda _: {"point": 3.0},
    )

    assert result.converged
    assert_allclose(result.values["x"], upper, rtol=1e-15)


def test_corrections_that_are_not_finite_are_not_converged() -> None:
    result = optimize_with_corrections(
        PARABOLA, "total", UNIT_LIMITS, corrections=lambda _: {"point": np.nan}
    )

    assert not result.converged


def test_problem_that_does_not_fit_raises() -> None:
    def at_zero(_: Mapping[str, ArrayLike]) -> dict[str, ArrayLike]:
        return {"point": 0.0}

    with pytest.raises(ValueError, match="no variable"):
        optimize_with_corrections(PARABOLA, "total", {}, corrections=at_zero)
    with pytest.raises(ValueError, match="start is not a variable within its limits: x"):
        optimize_with_corrections(
            PARABOLA, "total", UNIT_LIMITS, corrections=at_zero, start={"x": 2.0}
        )
    with pytest.raises(ValueError, match="both a variable and fixed: x"):
        optimize_with_corrections(
            PARABOLA, "total", UNIT_LIMITS, corrections=lambda _: {"point": 0.0, "x": 0.0}
        )
    with pytest.raises(ValueError, match="neither a variable nor fixed: point"):
        optimize_with_corrections(PARABOLA, "total", UNIT_LIMITS, corrections=lambda _: {})
