r"""Measure the field along its axis that a straight bar has because it twists.

Section 19.4 of ``docs/validation.md`` has the case and derives the closed form. Run it
from the root of the repository::

    uv run python -W ignore validation/twisted_bar.py

The bar has the cross-section of a winding pack, its current is uniform, and the
cross-section turns about the axis at a uniform rate. The current keeps its place in the
cross-section, as the turns of a wound conductor do, and winds around the axis, which
adds a field along it. The script prints that field over ``mu_0 I`` times the rate: on
the axis, at the place of the surface where the field of each coil of section 19.4 peaks,
and the least and the largest value on the surface. It takes them from the closed form,
which is of first order in the rate and needs the field of the bar without the twist.
That is ``winding_pack_magnetic_field`` on a circle so large that the bar is straight.
For the winding pack of section 19.4 it prints the same at the two places from bundles of
filaments, with the current and the rate of the first coil of that section. It is no
test: it imports ``bforge``.
"""

import sys

import numpy as np
from numpy.typing import NDArray

import bforge

FloatArray = NDArray[np.float64]

# The sides of a cross-section along its normal and along its binormal, in m: the winding
# pack of section 19.4, a square one and two flatter ones.
PACK_SIDES = (0.06, 0.04)
OTHER_SIDES = ((0.04, 0.04), (0.12, 0.04), (0.4, 0.04))
# The axis, and the place where the field of each of the four coils of section 19.4 peaks:
# offsets from the axis along the normal and along the binormal, in m.
PLACES: FloatArray = np.array([[0.0, 0.0], [-0.03, 0.005]])
# The current, in A, and the rate of the twist, in rad/m, of the first coil of that section.
COIL_CURRENT = 1.0e5
TWIST_RATE = 1.63771
# Radius of the circle that stands for a straight line, in m.
STRAIGHT_RADIUS = 1.0e6
SIDE_PLACE_COUNT = 1001
# Filaments along each side, half the length of the bar in m, and segments of a filament.
BUNDLES = (
    (16, 6.0, 12000),
    (32, 6.0, 12000),
    (64, 6.0, 12000),
    (16, 12.0, 24000),
    (16, 6.0, 24000),
)


def write(line: str) -> None:
    """Write one line to the standard output.

    Parameters
    ----------
    line : str
        The line, without its end.
    """
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def twist_field(offsets: FloatArray, sides: tuple[float, float]) -> FloatArray:
    """Evaluate the closed form of section 19.4 for the field that the twist adds.

    Parameters
    ----------
    offsets : FloatArray
        Offsets of the places from the axis along the normal and the binormal of the
        cross-section, in m, of shape ``(N, 2)``.
    sides : tuple[float, float]
        The sides of the cross-section along its normal and its binormal, in m.

    Returns
    -------
    FloatArray
        The field along the axis over ``mu_0 I`` times the rate of the twist at each
        place, dimensionless: ``1 / (2 pi) - t . (r x B_0) / (mu_0 I)``.
    """
    circle = np.array([[0.0, 0.0, 0.0], [0.0, STRAIGHT_RADIUS, 0.0], [STRAIGHT_RADIUS, 0.0, 0.0]])
    place_count = len(offsets)
    # Each place has a cross-section of its own, and those of a circle are all alike.
    straight_field = bforge.winding_pack_magnetic_field(
        circle,
        place_count,
        1.0,
        sides[0],
        sides[0] / sides[1],
        0.0,
        offsets[:, 0],
        offsets[:, 1],
    )
    normal = np.asarray(bforge.winding_pack_normal(circle, place_count, 0.0))
    binormal = np.asarray(bforge.winding_pack_binormal(circle, place_count, 0.0))
    offset_vector = offsets[:, :1] * normal + offsets[:, 1:] * binormal
    tangent = np.asarray(bforge.curve_tangent(circle, place_count))
    moment = np.sum(tangent * np.cross(offset_vector, np.asarray(straight_field)), axis=1)
    fraction: FloatArray = 1.0 / (2.0 * np.pi) - moment / bforge.MU_0
    return fraction


def bundle_twist_field(side_count: int, half_length: float, segment_count: int) -> FloatArray:
    """Sum the field along the axis of a twisted bundle of filaments at ``PLACES``.

    Parameters
    ----------
    side_count : int
        Number of filaments along each side of the cross-section of section 19.4, at the
        centres of equal cells.
    half_length : float
        Half the length of the bar, in m. The places are midway.
    segment_count : int
        Number of segments of each filament.

    Returns
    -------
    FloatArray
        The field along the axis over ``mu_0 I`` times the rate of the twist at each of
        ``PLACES``, dimensionless.
    """
    height = np.linspace(-half_length, half_length, segment_count + 1)
    cosine, sine = np.cos(TWIST_RATE * height), np.sin(TWIST_RATE * height)
    cell = (np.arange(side_count) + 0.5) / side_count - 0.5
    places = np.column_stack([PLACES, np.zeros(len(PLACES))])
    along_axis = np.zeros(len(PLACES))
    for first in cell * PACK_SIDES[0]:
        for second in cell * PACK_SIDES[1]:
            filament = np.column_stack(
                [first * cosine - second * sine, first * sine + second * cosine, height]
            )
            field = bforge.filament_magnetic_field(places, filament, COIL_CURRENT / side_count**2)
            along_axis += np.asarray(field)[:, 2]
    fraction: FloatArray = along_axis / (bforge.MU_0 * COIL_CURRENT * TWIST_RATE)
    return fraction


def main() -> None:
    """Print the field of the twist from the closed form and from bundles of filaments."""
    write("field along the axis that the twist adds, over mu_0 I times the rate of the twist")
    along_side = np.linspace(-0.5, 0.5, SIDE_PLACE_COUNT)
    ends = np.full(SIDE_PLACE_COUNT, 0.5)
    for sides in (PACK_SIDES, *OTHER_SIDES):
        # The cross-section has two axes of symmetry, so two of its four sides are enough.
        surface = np.concatenate(
            [np.column_stack([ends, along_side]), np.column_stack([along_side, ends])]
        ) * np.array(sides)
        on_surface = twist_field(surface, sides)
        axis = twist_field(PLACES[:1], sides)[0]
        write(
            f"  {sides[0]} m by {sides[1]} m, closed form: {axis:+.5f} on the axis, "
            f"{np.min(on_surface):+.5f} to {np.max(on_surface):+.5f} on the surface"
        )
    closed_form = twist_field(PLACES, PACK_SIDES)
    size = bforge.MU_0 * COIL_CURRENT * TWIST_RATE
    write(
        f"{PACK_SIDES[0]} m by {PACK_SIDES[1]} m at {PLACES[1, 0]} m along the normal and "
        f"{PLACES[1, 1]} m along the binormal, closed form: {closed_form[1]:+.5f}"
    )
    write(
        f"with {COIL_CURRENT:.0f} A and {TWIST_RATE} rad/m: {closed_form[0] * size:+.4e} T on "
        f"the axis and {closed_form[1] * size:+.4e} T at that place"
    )
    for side_count, half_length, segment_count in BUNDLES:
        bundle = bundle_twist_field(side_count, half_length, segment_count)
        write(
            f"  {side_count} by {side_count} filaments of {segment_count} segments over "
            f"{2.0 * half_length} m: {bundle[0]:+.5f} on the axis, {bundle[1]:+.5f} at that place"
        )


if __name__ == "__main__":
    main()
