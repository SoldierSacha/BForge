"""Where the centroid frame of Singh et al. (2020) differs or fails.

The sheet is ``validation/audits/singh_2020.md``. Run it from the repository root with the
system Python and NumPy alone::

    python3 -I validation/audits/singh_2020_checks/centroid_and_near_radial.py

It takes nothing from ``bforge`` and prints two side checks.

1. Eq. (3.1) of Singh defines the centroid as the mean of r over the parameter phi,
   equal to X_c0. McGreivy et al. (arXiv:2009.00196, Eq. (11)) call R_c0 "the center of
   mass". Read literally, the centre of mass of a uniform wire is the mean over the arc
   length. This prints how far apart the two are on GENERAL_CURVE of the tests, and how
   much the normal of Eq. (3.3) turns if the arc-length mean is used instead.
2. Singh p. 7: the frame "should not suffer from rapid rotation ... This is not true in
   the specific case where a coil segment is oriented parallel to a ray originating
   from the coil centroid." The curve (cos phi + sin 2phi, sin phi - sin(2phi)/2,
   eps sin 2phi), in m, is planar for eps = 0 and then has its tangent along the ray at
   three points. For each eps this prints the largest rate of turn of the normal on the
   curve, in rad/m, with the curvature of the curve and the angle of the tangent from the
   ray at that point. Then, near each of the three points, it prints the smallest angle of
   the tangent from the ray, the curvature there, their ratio and the largest rate of
   turn of the normal.
"""

import sys

import numpy as np

# GENERAL_CURVE of tests/test_winding_pack.py, as Singh's coefficients of Eq. (2.1), in m.
GENERAL = {
    "constant": [0.0, 0.0, 0.0],
    "cosines": [[1.6, 0.0, 0.0], [0.0, 0.05, 0.3]],
    "sines": [[0.0, 1.0, 0.0], [0.1, 0.0, 0.25]],
}
# Points of the grid of the second check, and half the width in phi of the window
# around each point at which the tangent of the planar curve lies along the ray.
POINT_COUNT = 200000
WINDOW = 0.25


def series(
    constant: list[float],
    cosines: list[list[float]],
    sines: list[list[float]],
    phi: np.ndarray,
    order: int,
) -> np.ndarray:
    """Return Eq. (2.1), in m, differentiated ``order`` times in phi at each of ``phi``.

    ``cosines[n - 1]`` and ``sines[n - 1]`` are X_cn and X_sn, and ``constant`` is X_c0.
    """
    total = np.zeros((phi.size, 3)) + (np.asarray(constant, float) if order == 0 else 0.0)
    for n, (cosine, sine) in enumerate(zip(cosines, sines, strict=True), start=1):
        shift = 0.5 * np.pi * order
        total += n**order * (
            np.outer(np.cos(n * phi + shift), cosine) + np.outer(np.sin(n * phi + shift), sine)
        )
    return total


def normal(
    constant: list[float],
    cosines: list[list[float]],
    sines: list[list[float]],
    phi: np.ndarray,
    centroid: np.ndarray,
) -> np.ndarray:
    """Return the unit normal of Eq. (3.3) at each of ``phi``, from the given centroid in m."""
    position = series(constant, cosines, sines, phi, 0)
    velocity = series(constant, cosines, sines, phi, 1)
    tangent = velocity / np.linalg.norm(velocity, axis=1, keepdims=True)
    delta = position - centroid
    across = delta - np.sum(delta * tangent, axis=1, keepdims=True) * tangent
    return across / np.linalg.norm(across, axis=1, keepdims=True)


def arc_length_centroid() -> None:
    """Print the arc-length mean of GENERAL_CURVE and how far it turns the normal."""
    phi = 2.0 * np.pi * np.arange(4096) / 4096
    position = series(**GENERAL, phi=phi, order=0)
    speed = np.linalg.norm(series(**GENERAL, phi=phi, order=1), axis=1)
    arc_mean = np.sum(position * speed[:, None], axis=0) / np.sum(speed)
    sys.stdout.write(
        f"1. GENERAL_CURVE: X_c0 = {GENERAL['constant']}, "
        f"arc-length mean = {np.round(arc_mean, 4)} m\n"
    )
    normal_parameter = normal(**GENERAL, phi=phi, centroid=np.asarray(GENERAL["constant"], float))
    normal_arc = normal(**GENERAL, phi=phi, centroid=arc_mean)
    angle = np.degrees(np.arccos(np.clip(np.sum(normal_parameter * normal_arc, axis=1), -1, 1)))
    sys.stdout.write(
        f"   the normal turns by up to {angle.max():.1f} deg (median {np.median(angle):.1f} deg)\n"
    )


def near_radial_curve(eps: float) -> dict[str, list[list[float]] | list[float]]:
    """Return Singh's coefficients, in m, of the curve of the second check at height ``eps``."""
    return {
        "constant": [0.0, 0.0, 0.0],
        "cosines": [[1.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
        "sines": [[0.0, 1.0, 0.0], [1.0, -0.5, eps]],
    }


def radial_tangent_parameters(phi: np.ndarray) -> np.ndarray:
    """Return the phi at which the tangent of the planar curve, eps = 0, lies along the ray."""
    planar = near_radial_curve(0.0)
    position = series(**planar, phi=phi, order=0)
    velocity = series(**planar, phi=phi, order=1)
    across = position[:, 0] * velocity[:, 1] - position[:, 1] * velocity[:, 0]
    # The first point is such a point, at which the product is zero to rounding.
    crossings = np.nonzero(across[1:-1] * across[2:] < 0.0)[0] + 1
    return np.concatenate([[0.0], phi[crossings]])


def near_radial_turn() -> None:
    """Print how fast the normal turns where the tangent is nearly along the ray."""
    fine = 2.0 * np.pi * np.arange(POINT_COUNT) / POINT_COUNT
    radial_parameters = radial_tangent_parameters(fine)
    for eps in (0.1, 0.01, 0.001):
        near = near_radial_curve(eps)
        position = series(**near, phi=fine, order=0)
        velocity = series(**near, phi=fine, order=1)
        speed = np.linalg.norm(velocity, axis=1)
        curvature = (
            np.linalg.norm(np.cross(velocity, series(**near, phi=fine, order=2)), axis=1) / speed**3
        )
        tangent = velocity / speed[:, None]
        ray = position / np.linalg.norm(position, axis=1, keepdims=True)
        angle = np.arctan2(
            np.linalg.norm(np.cross(tangent, ray), axis=1), np.abs(np.sum(tangent * ray, axis=1))
        )
        n_fine = normal(**near, phi=fine, centroid=np.zeros(3))
        rate = np.linalg.norm(np.diff(n_fine, axis=0), axis=1) / (fine[1] - fine[0])
        rate_per_length = rate / speed[:-1]
        fastest = int(rate_per_length.argmax())
        sys.stdout.write(
            f"2. eps = {eps:g}: largest turn of the normal {rate_per_length.max():.3g} rad/m "
            f"(median {np.median(rate_per_length):.3g} rad/m) at phi = {fine[fastest]:.3f}, "
            f"where the curvature is {curvature[fastest]:.3g} /m and the tangent is "
            f"{angle[fastest]:.3g} rad from the ray\n"
        )
        for radial_parameter in radial_parameters:
            offset = np.abs(np.angle(np.exp(1j * (fine[:-1] - radial_parameter))))
            window = np.nonzero(offset < WINDOW)[0]
            nearest = window[angle[window].argmin()]
            sys.stdout.write(
                f"   near phi = {radial_parameter:.3f}: tangent within {angle[nearest]:.3g} rad "
                f"of the ray, curvature there {curvature[nearest]:.3g} /m, ratio "
                f"{curvature[nearest] / angle[nearest]:.3g} rad/m, largest turn "
                f"{rate_per_length[window].max():.3g} rad/m\n"
            )


def main() -> None:
    """Print both side checks."""
    arc_length_centroid()
    near_radial_turn()


if __name__ == "__main__":
    main()
