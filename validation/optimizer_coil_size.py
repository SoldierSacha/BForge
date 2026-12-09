r"""Run ``optimize`` on a stage-two problem of a generic target, at the size of a coil set.

Section 13.6 of ``docs/validation.md`` reports what this gives. Run it from the root of
the repository, with the number of coils in half a field period, the order of their
Fourier series, the number of points on each, the number of surface points along each
angle, the iteration limit and ``held`` or ``free``::

    uv run python -W ignore validation/optimizer_coil_size.py 3 3 48 12 800 held
    uv run python -W ignore validation/optimizer_coil_size.py 3 3 48 12 800 free
    uv run python -W ignore validation/optimizer_coil_size.py 4 5 64 16 3000 held

The target is a rotating ellipse of two field periods, which no validation of a coil
function uses. The coils start as circles in planes through the axis and are completed
by stellarator symmetry. The squared normal field on half a field period is minimized,
with the coefficients of the coils as one array of variables, subject to five
constraints: the sum of the lengths, the smallest distance between two coils, the
smallest distance to the surface, the smallest bend radius and the largest force per
length.

Shifting the origin of the curve parameter of a coil changes its coefficients and not
the coil. With ``held``, one coefficient of each coil has equal limits, which takes that
freedom away: the component along the axis of the first cosine row, which a shift of the
origin changes at first order for a coil that starts in a plane through the axis. With
``free``, every coefficient varies.

The symmetry, the field and the surface are written out here, as they were when section
13.6 was produced: ``bforge`` had no functions for them until pull request 9b of release
3. This script is no test of them: it is a consistency check of the optimizer on a
problem of that size and kind.
"""

import math
import sys
import time

import jax
import jax.numpy as jnp
import numpy as np
from jax.scipy.special import logsumexp

import bforge
from bforge.coil_set import _coil_set_derivative
from bforge.constants import MU_0

FIELD_PERIODS = 2
MAJOR_RADIUS = 1.0
MINOR_RADIUS = 0.22
ELLIPSE_AMPLITUDE = 0.07
COIL_RADIUS = 0.5
COIL_CURRENT = 1.0e5
CONDUCTOR_RADIUS = 0.02
# Lengths within a few of this of the smallest share the weight of a smooth minimum, in m.
SMOOTHING_LENGTH = 1.0e-3
# The same for the smooth maximum of the force per length, in N/m.
SMOOTHING_FORCE = 1.0e3
# Half the distance between the limits of a coefficient of the first harmonic, in m. The
# limits of a higher harmonic are closer by its order.
HALF_SPAN = 0.4


def surface(angle_count: int) -> tuple[jax.Array, jax.Array, jax.Array]:
    """Return points of half a field period of the target, their unit normals and their areas."""
    toroidal = (jnp.arange(angle_count) + 0.5) * math.pi / (FIELD_PERIODS * angle_count)
    poloidal = jnp.arange(angle_count) * 2.0 * math.pi / angle_count

    def position(angles: jax.Array) -> jax.Array:
        poloidal_angle, toroidal_angle = angles
        turned = poloidal_angle - FIELD_PERIODS * toroidal_angle
        radius = (
            MAJOR_RADIUS
            + MINOR_RADIUS * jnp.cos(poloidal_angle)
            + ELLIPSE_AMPLITUDE * jnp.cos(turned)
        )
        height = MINOR_RADIUS * jnp.sin(poloidal_angle) - ELLIPSE_AMPLITUDE * jnp.sin(turned)
        return jnp.stack(
            [radius * jnp.cos(toroidal_angle), radius * jnp.sin(toroidal_angle), height]
        )

    grid = jnp.stack(jnp.meshgrid(poloidal, toroidal, indexing="ij"), axis=-1).reshape(-1, 2)
    tangents = jax.vmap(jax.jacfwd(position))(grid)
    area_vector = jnp.cross(tangents[:, :, 1], tangents[:, :, 0])
    length = jnp.linalg.norm(area_vector, axis=-1)
    element = (math.pi / (FIELD_PERIODS * angle_count)) * (2.0 * math.pi / angle_count)
    return jax.vmap(position)(grid), area_vector / length[:, None], length * element


def symmetry() -> tuple[jax.Array, jax.Array]:
    """Return the matrices that map a coil to its images, and the signs of their currents."""
    half_turn = np.diag([1.0, -1.0, -1.0])
    matrices, signs = [], []
    for period in range(FIELD_PERIODS):
        angle = 2.0 * math.pi * period / FIELD_PERIODS
        rotation = np.array(
            [
                [math.cos(angle), -math.sin(angle), 0.0],
                [math.sin(angle), math.cos(angle), 0.0],
                [0.0, 0.0, 1.0],
            ]
        )
        matrices += [rotation.T, (half_turn @ rotation).T]
        signs += [1.0, -1.0]
    return jnp.asarray(np.array(matrices)), jnp.asarray(np.array(signs))


def start_coils(coil_count: int, order: int) -> np.ndarray:
    """Return circles in planes through the axis, evenly spaced in half a field period."""
    coefficients = np.zeros((coil_count, 2 * order + 1, 3))
    for coil in range(coil_count):
        angle = (coil + 0.5) * math.pi / (FIELD_PERIODS * coil_count)
        direction = np.array([math.cos(angle), math.sin(angle), 0.0])
        coefficients[coil, 0] = MAJOR_RADIUS * direction
        coefficients[coil, 1] = [0.0, 0.0, -COIL_RADIUS]
        coefficients[coil, 2] = COIL_RADIUS * direction
    return coefficients


def coil_problem(coil_count: int, point_count: int, angle_count: int) -> bforge.Assembly:
    """Assemble the squared flux of a coil set and the five quantities that are constrained."""
    points, normals, areas = surface(angle_count)
    matrices, signs = symmetry()
    half_period_currents = jnp.full((coil_count,), COIL_CURRENT)

    def every_coil(coefficients: jax.Array) -> tuple[jax.Array, jax.Array]:
        images = jnp.einsum("cmi,sij->scmj", coefficients, matrices)
        currents = signs[:, None] * half_period_currents[None, :]
        return images.reshape(-1, *coefficients.shape[1:]), currents.reshape(-1)

    def squared_flux(coefficients: jax.Array) -> jax.Array:
        coils, currents = every_coil(coefficients)
        position = _coil_set_derivative(coils, point_count, 0)
        velocity = _coil_set_derivative(coils, point_count, 1)

        def kernel_sum(coil: tuple[jax.Array, jax.Array, jax.Array]) -> jax.Array:
            coil_position, coil_velocity, current = coil
            separation = points[:, None, :] - coil_position[None, :, :]
            distance_cubed = jnp.sum(separation**2, axis=-1) ** 1.5
            kernel = jnp.cross(coil_velocity[None, :, :], separation) / distance_cubed[..., None]
            return current * jnp.sum(kernel, axis=1)

        field = (
            MU_0
            / (2.0 * point_count)
            * jnp.sum(jax.lax.map(kernel_sum, (position, velocity, currents)), axis=0)
        )
        return 0.5 * jnp.sum(jnp.sum(field * normals, axis=-1) ** 2 * areas)

    def total_length(coefficients: jax.Array) -> jax.Array:
        lengths = jax.vmap(lambda curve: bforge.curve_length(curve, point_count))(coefficients)
        return jnp.sum(lengths)

    def coil_distance(coefficients: jax.Array) -> jax.Array:
        return bforge.curve_set_coil_distance(
            every_coil(coefficients)[0], point_count, SMOOTHING_LENGTH
        )

    def plasma_distance(coefficients: jax.Array) -> jax.Array:
        return bforge.curve_set_plasma_distance(
            every_coil(coefficients)[0], point_count, points, SMOOTHING_LENGTH
        )

    def bend_radius(coefficients: jax.Array) -> jax.Array:
        radii = jax.vmap(
            lambda curve: bforge.curve_bend_radius(curve, point_count, SMOOTHING_LENGTH)
        )(coefficients)
        return -SMOOTHING_LENGTH * logsumexp(-radii / SMOOTHING_LENGTH)

    def peak_force(coefficients: jax.Array) -> jax.Array:
        coils, currents = every_coil(coefficients)
        force = bforge.curve_set_force_per_length(coils, point_count, currents, CONDUCTOR_RADIUS)
        size = jnp.linalg.norm(force[:coil_count], axis=-1)
        return SMOOTHING_FORCE * logsumexp(size / SMOOTHING_FORCE)

    return bforge.assemble(
        {
            "squared_flux": squared_flux,
            "total_length": total_length,
            "coil_distance": coil_distance,
            "plasma_distance": plasma_distance,
            "bend_radius": bend_radius,
            "peak_force": peak_force,
        }
    )


def main(arguments: list[str]) -> None:
    """Optimize the coils once and print what ``optimize`` reports."""
    coil_count, order, point_count, angle_count, iteration_limit = (
        int(argument) for argument in arguments[:5]
    )
    is_held = arguments[5] == "held"
    problem = coil_problem(coil_count, point_count, angle_count)
    start = start_coils(coil_count, order)
    harmonic = (np.arange(2 * order + 1) + 1) // 2
    half_span = HALF_SPAN / np.maximum(harmonic, 1)[None, :, None] * np.ones_like(start)
    if is_held:
        half_span[:, 2, 2] = 0.0
    at_start = problem.evaluate({"coefficients": start})
    # Bounds taken from the start alone: a little more length, the two distances and
    # the bend radius below their starting values, and a force a little below.
    constraints = [
        bforge.at_most("total_length", 1.1 * float(at_start["total_length"])),
        bforge.at_least("coil_distance", 0.8 * float(at_start["coil_distance"])),
        bforge.at_least("plasma_distance", 0.85 * float(at_start["plasma_distance"])),
        bforge.at_least("bend_radius", 0.5 * float(at_start["bend_radius"])),
        bforge.at_most("peak_force", 0.97 * float(at_start["peak_force"])),
    ]

    began = time.perf_counter()
    result = bforge.optimize(
        problem,
        "squared_flux",
        {"coefficients": (start - half_span, start + half_span)},
        constraints=constraints,
        start={"coefficients": start},
        iteration_limit=iteration_limit,
    )
    elapsed = time.perf_counter() - began

    varied = int(np.sum(half_span > 0.0))
    sys.stdout.write(
        f"{coil_count} coils of order {order} in half a period, {'held' if is_held else 'free'}: "
        f"{varied} variables, {point_count} points a coil, {angle_count**2} surface points\n"
        f"squared flux {float(at_start['squared_flux']):.6e} -> "
        f"{float(result.values['squared_flux']):.6e} T^2 m^2\n"
        f"converged {result.converged}, {result.iteration_count} iterations, {elapsed:.0f} s: "
        f"{result.message}\n"
    )
    for constraint, multiplier, ends in zip(
        constraints, result.multipliers, result.multiplier_ranges, strict=True
    ):
        sys.stdout.write(
            f"  {constraint.quantity} {constraint.relation} {constraint.bound:.6g}: "
            f"{float(result.values[constraint.quantity]):.6g}, multiplier {multiplier:.4e}, "
            f"range {ends[0]:.4e} to {ends[1]:.4e}\n"
        )


if __name__ == "__main__":
    main(sys.argv[1:])
