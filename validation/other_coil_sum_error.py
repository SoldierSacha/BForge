"""Error of the sum for the field of another coil, for section 9.7 of ``docs/validation.md``.

Run it with the project's interpreter, from the root of the repository::

    uv run python validation/other_coil_sum_error.py

The source coil is a circle of radius 1 m in the plane z = 0, centred on the origin. A
second circle, the field coil, stands at a distance ``d`` from it in one of four
arrangements:

- ``side by side``: of the same radius, on the same axis, at z = d, as the turns of a
  solenoid are;
- ``in the plane, around``: of radius 1 + d, in the plane and on the centre of the
  source coil, so that it lies outside it;
- ``in the plane, beside``: of the same radius, in the plane of the source coil, with
  its centre at x = 2 + d, so that it lies outside it;
- ``in the plane, within``: of radius 1 - d, in the plane and on the centre of the
  source coil, so that it lies inside it.

The two arrangements outside the source coil in its plane have the same point nearest
to it, at x = 1 + d on the x axis.

For ``N`` points on each coil the distance is ``d = 2 pi / N``, the spacing of the
points along the source coil, and the field is also summed over ``2 N`` points, at half
that spacing. ``curve_set_magnetic_field`` sums the field of the source coil over its
grid, which is the sum that ``curve_set_force_per_length`` adds to the field of a coil
itself. It is evaluated at 32 times as many points along the field coil as there are on
the source coil, which put a point of the grid of the field coil at 32 places in each
spacing of its grid, and
compared with the closed form of the field of a circular loop, in complete elliptic
integrals of SciPy. The error printed is the largest, over these points, of the norm of
the difference of the two field vectors over the norm of the closed form.

The force check repeats the measurement with ``curve_set_force_per_length``: the force
per length on the field coil in the set of both coils, less that on the field coil
alone, against the cross product of its tangent with the closed form, for the field
coil turned by each of the 32 places.

It prints one line for each arrangement and number of points: the arrangement and
``d``, then, for the spacing ``d`` (``N`` points) and for the spacing ``d / 2`` (``2 N``
points), the error of the field, the error of the force check and the ratio of the error
of the field to that of ``side by side`` at the same distance and number of points.
"""

import sys

import numpy as np
from scipy.special import ellipe, ellipk

import bforge

MU_0 = 1.25663706127e-6
SOURCE_RADIUS = 1.0
CURRENT = 1.0
CONDUCTOR_RADIUS = 1.0e-3
POINT_COUNTS = [8, 16, 32, 64]
PLACES_PER_SPACING = 32
ARRANGEMENTS = [
    "side by side",
    "in the plane, around",
    "in the plane, beside",
    "in the plane, within",
]


def circle_coefficients(
    centre: tuple[float, float, float], radius: float, phase: float
) -> np.ndarray:
    """Return the Fourier coefficients of a circle parallel to the plane z = 0.

    Parameters
    ----------
    centre : tuple[float, float, float]
        Centre of the circle, in m.
    radius : float
        Radius of the circle, in m.
    phase : float
        Angle of the point at curve parameter zero from the x axis, in rad.

    Returns
    -------
    np.ndarray
        The coefficients, in m, of shape ``(3, 3)``, in the order of ``curve_position``,
        for the circle run anticlockwise about the z axis.
    """
    return np.array(
        [
            centre,
            [-radius * np.sin(phase), radius * np.cos(phase), 0.0],
            [radius * np.cos(phase), radius * np.sin(phase), 0.0],
        ]
    )


def field_coil(arrangement: str, distance: float) -> tuple[tuple[float, float, float], float]:
    """Return the centre and the radius of the field coil of an arrangement.

    Parameters
    ----------
    arrangement : str
        One of ``ARRANGEMENTS``.
    distance : float
        Distance ``d`` between the two coils, in m.

    Returns
    -------
    tuple[tuple[float, float, float], float]
        The centre, in m, and the radius, in m, of the field coil.
    """
    centres_and_radii = {
        "side by side": ((0.0, 0.0, distance), SOURCE_RADIUS),
        "in the plane, around": ((0.0, 0.0, 0.0), SOURCE_RADIUS + distance),
        "in the plane, beside": ((2.0 * SOURCE_RADIUS + distance, 0.0, 0.0), SOURCE_RADIUS),
        "in the plane, within": ((0.0, 0.0, 0.0), SOURCE_RADIUS - distance),
    }
    return centres_and_radii[arrangement]


def loop_field(position: np.ndarray) -> np.ndarray:
    """Return the closed form of the field of the source coil.

    Parameters
    ----------
    position : np.ndarray
        Field points off the axis of the source coil, in m, of shape ``(P, 3)``.

    Returns
    -------
    np.ndarray
        The magnetic field, in T, of shape ``(P, 3)``: the classical expressions in
        complete elliptic integrals of M. Ortner, P. Leitner and F. Slanovc, Magnetism 3,
        11 (2023), DOI 10.3390/magnetism3010002, Eqs. (5a) and (5b), which SciPy takes
        as functions of the parameter ``k**2``.
    """
    radial_distance = np.hypot(position[:, 0], position[:, 1]) / SOURCE_RADIUS
    height = position[:, 2] / SOURCE_RADIUS
    farthest = height**2 + (1.0 + radial_distance) ** 2
    modulus_squared = 4.0 * radial_distance / farthest
    complement_squared = (height**2 + (1.0 - radial_distance) ** 2) / farthest
    first_kind = ellipk(modulus_squared)
    second_kind = ellipe(modulus_squared)
    scale = (
        MU_0
        * CURRENT
        / (8.0 * np.pi * SOURCE_RADIUS)
        * np.sqrt(modulus_squared)
        / (np.sqrt(radial_distance) * complement_squared)
    )
    radial_field = (
        scale
        * height
        / radial_distance
        * ((1.0 + complement_squared) * second_kind - 2.0 * complement_squared * first_kind)
    )
    axial_field = scale * (
        2.0 * complement_squared * first_kind
        - (1.0 + complement_squared - modulus_squared / radial_distance) * second_kind
    )
    return np.stack(
        [
            radial_field * position[:, 0] / (radial_distance * SOURCE_RADIUS),
            radial_field * position[:, 1] / (radial_distance * SOURCE_RADIUS),
            axial_field,
        ],
        axis=1,
    )


def field_error(arrangement: str, distance: float, point_count: int) -> float:
    """Return the largest relative error of the summed field along the field coil.

    Parameters
    ----------
    arrangement : str
        One of ``ARRANGEMENTS``.
    distance : float
        Distance ``d`` between the two coils, in m.
    point_count : int
        Number of points of the grid of the source coil.

    Returns
    -------
    float
        The largest norm of the error of the field vector over the norm of the closed
        form, dimensionless.
    """
    centre, radius = field_coil(arrangement, distance)
    angle = (
        2.0
        * np.pi
        * np.arange(point_count * PLACES_PER_SPACING)
        / (point_count * PLACES_PER_SPACING)
    )
    position = np.stack(
        [
            centre[0] + radius * np.cos(angle),
            centre[1] + radius * np.sin(angle),
            np.full_like(angle, centre[2]),
        ],
        axis=1,
    )
    source = circle_coefficients((0.0, 0.0, 0.0), SOURCE_RADIUS, 0.0)
    summed = np.asarray(bforge.curve_set_magnetic_field([source], point_count, [CURRENT], position))
    closed_form = loop_field(position)
    error = np.linalg.norm(summed - closed_form, axis=1) / np.linalg.norm(closed_form, axis=1)
    return float(np.max(error))


def force_error(arrangement: str, distance: float, point_count: int) -> float:
    """Return the largest relative error of the force of the source coil on the field coil.

    Parameters
    ----------
    arrangement : str
        One of ``ARRANGEMENTS``.
    distance : float
        Distance ``d`` between the two coils, in m.
    point_count : int
        Number of points of the grid of each coil.

    Returns
    -------
    float
        The largest norm of the error of the force per length that the source coil
        exerts on the field coil over the norm of its value from the closed form,
        dimensionless.
    """
    centre, radius = field_coil(arrangement, distance)
    source = circle_coefficients((0.0, 0.0, 0.0), SOURCE_RADIUS, 0.0)
    largest = 0.0
    for place in range(PLACES_PER_SPACING):
        phase = 2.0 * np.pi * place / (point_count * PLACES_PER_SPACING)
        field = circle_coefficients(centre, radius, phase)
        both = bforge.curve_set_force_per_length(
            [field, source], point_count, [CURRENT, CURRENT], CONDUCTOR_RADIUS
        )
        alone = bforge.curve_set_force_per_length([field], point_count, [CURRENT], CONDUCTOR_RADIUS)
        summed = np.asarray(both[0] - alone[0])
        position = np.asarray(bforge.curve_position(field, point_count))
        angle = phase + 2.0 * np.pi * np.arange(point_count) / point_count
        tangent = np.stack([-np.sin(angle), np.cos(angle), np.zeros_like(angle)], axis=1)
        closed_form = CURRENT * np.cross(tangent, loop_field(position))
        error = np.linalg.norm(summed - closed_form, axis=1) / np.linalg.norm(closed_form, axis=1)
        largest = max(largest, float(np.max(error)))
    return largest


def main() -> None:
    """Print the error of each arrangement at each distance and spacing."""
    side_by_side: dict[tuple[int, int], float] = {}
    for arrangement in ARRANGEMENTS:
        for point_count in POINT_COUNTS:
            distance = 2.0 * np.pi * SOURCE_RADIUS / point_count
            line = f"{arrangement}; d = {distance:.4f} m"
            for spacing, count in (("d", point_count), ("d / 2", 2 * point_count)):
                error = field_error(arrangement, distance, count)
                if arrangement == "side by side":
                    side_by_side[point_count, count] = error
                line += (
                    f"; spacing {spacing}, {count} points: field {error:.3e}, "
                    f"force {force_error(arrangement, distance, count):.3e}, "
                    f"ratio to side by side {error / side_by_side[point_count, count]:.2f}"
                )
            sys.stdout.write(line + "\n")


if __name__ == "__main__":
    main()
