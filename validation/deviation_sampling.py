"""Sample coil sets with deviations, and print what section 16.3 of the validation reports.

Run it from the root of the repository, with the project's own interpreter::

    uv run python validation/deviation_sampling.py

It imports ``bforge``, and it takes the coil set, the boundary, the covariance of the
deviations as their source prints it and the sum of the field over the points of a coil
from ``tests/test_deviation.py``, which it loads by its path: the samples are drawn and
their fluxes are summed as in the test of section 16.2 of ``docs/validation.md``. It is
no validation. Its numbers were read after the tests of sections 16.1 and 16.2 had run,
and section 16.3 gives them as reported only:

- the mean flux of 2,000 pairs of sampled coil sets for 40 other seeds, each as its
  distance from ``f + sigma^2 c S`` in standard errors;
- the same mean for 20,000 pairs at standard deviations from 1 mm to 50 mm, which shows
  the terms of fourth order, with the spread of the flux of one coil set;
- the sensitivity against the number of points on a coil, at four correlation angles,
  and for the coaxial pair of section 16.1;
- the time of one call for four coils in half a field period.
"""

import importlib.util
import sys
import time
from pathlib import Path
from types import ModuleType

import jax
import numpy as np

import bforge

REPOSITORY = Path(__file__).resolve().parent.parent
PAIR_COUNT = 2000
OTHER_SEEDS = range(100, 140)
LARGE_PAIR_COUNT = 20000
STANDARD_DEVIATIONS = (1.0e-3, 3.0e-3, 1.0e-2, 2.0e-2, 3.0e-2, 5.0e-2)
CORRELATION_ANGLES = (0.4 * np.pi, np.pi, 0.5, 0.2)
POINT_COUNTS = (8, 12, 16, 24, 32, 48, 64, 96)
CONVERGED_POINT_COUNT = 128
PAIR_POINT_COUNTS = (16, 20, 24, 28, 32, 36, 40, 48, 64)
PAIR_CONVERGED_POINT_COUNT = 160


def write_line(line: str) -> None:
    """Write one line of a report to the standard output.

    Parameters
    ----------
    line : str
        The line, without its end.
    """
    sys.stdout.write(line + "\n")


def load_test_cases() -> ModuleType:
    """Import ``tests/test_deviation.py``, which is in no package, by its path.

    Returns
    -------
    ModuleType
        The module of the tests, with the coil set, the boundary, the covariance as
        printed and the sum of the field of section 16 of ``docs/validation.md``.
    """
    specification = importlib.util.spec_from_file_location(
        "test_deviation", REPOSITORY / "tests" / "test_deviation.py"
    )
    if specification is None or specification.loader is None:
        raise ImportError("tests/test_deviation.py cannot be loaded")
    module = importlib.util.module_from_spec(specification)
    sys.modules["test_deviation"] = module
    specification.loader.exec_module(module)
    return module


class Sampler:
    """Draws of the eight coils of section 16.2 with the kernel as printed.

    Parameters
    ----------
    cases : ModuleType
        The module of ``tests/test_deviation.py``.
    """

    def __init__(self, cases: ModuleType) -> None:
        self.cases = cases
        self.point_count = cases.POINT_COUNT
        self.angle = cases.SOURCE_ANGLE
        self.coil_position, self.coil_tangent, self.currents = cases.eight_coils()
        self.boundary = cases.whole_ellipse()
        covariance = cases.printed_covariance(self.angle).reshape(
            2 * self.point_count, 2 * self.point_count
        )
        variance, direction = np.linalg.eigh(covariance)
        kept = variance > 1e-12 * variance.max()
        self.factor = direction[:, kept] * np.sqrt(variance[kept])
        self.design_flux = float(
            cases.coil_points_flux(
                self.coil_position, self.coil_tangent, self.currents, self.boundary
            )
        )
        sensitivity = bforge.curve_set_deviation_sensitivity(
            cases.BASE_COILS,
            self.point_count,
            cases.BASE_CURRENTS,
            cases.FIELD_PERIODS,
            cases.ROTATING_ELLIPSE,
            *cases.ELLIPSE_GRID,
            self.angle,
        )
        # With the kernel as printed, the expected flux grows by sigma^2 times this.
        self.printed_sensitivity = cases.value_at_zero(self.angle) * float(sensitivity)
        self.pair_fluxes = jax.jit(self._pair_fluxes)

    def _pair_fluxes(
        self, position_deviation: jax.Array, tangent_deviation: jax.Array
    ) -> tuple[jax.Array, jax.Array]:
        """Fluxes of the coil sets with given deviations and with their opposites.

        Parameters
        ----------
        position_deviation : jax.Array
            Deviation of each point of each coil of each pair, in m, of shape
            ``(pairs, 8, N, 3)``.
        tangent_deviation : jax.Array
            Its derivative with respect to the curve parameter, in m, of the same shape.

        Returns
        -------
        tuple[jax.Array, jax.Array]
            The relative squared flux of each coil set with the deviations and of each
            with their opposites, in m^2, both of shape ``(pairs,)``.
        """

        def both(pair: tuple[jax.Array, jax.Array]) -> tuple[jax.Array, jax.Array]:
            """Flux of one coil set and of the one with the opposite deviations.

            Parameters
            ----------
            pair : tuple[jax.Array, jax.Array]
                The deviations of the points and of the tangents of one pair, in m.

            Returns
            -------
            tuple[jax.Array, jax.Array]
                The two relative squared fluxes, in m^2.
            """
            position, tangent = pair
            flux = self.cases.coil_points_flux
            return (
                flux(
                    self.coil_position + position,
                    self.coil_tangent + tangent,
                    self.currents,
                    self.boundary,
                ),
                flux(
                    self.coil_position - position,
                    self.coil_tangent - tangent,
                    self.currents,
                    self.boundary,
                ),
            )

        fluxes: tuple[jax.Array, jax.Array] = jax.lax.map(
            both, (position_deviation, tangent_deviation)
        )
        return fluxes

    def sample(
        self, seed: int, pair_count: int, standard_deviation: float
    ) -> tuple[float, float, float]:
        """Mean growth of the flux over pairs of sampled coil sets.

        Parameters
        ----------
        seed : int
            Seed of ``numpy.random.default_rng``.
        pair_count : int
            Number of pairs of coil sets.
        standard_deviation : float
            The ``sigma`` of the kernel as printed, in m.

        Returns
        -------
        tuple[float, float, float]
            The mean over the pairs of the flux less that of the design, its standard
            error and the standard deviation of the flux of one coil set, in m^2.
        """
        generator = np.random.default_rng(seed)
        draws = generator.standard_normal((pair_count, 8, 3, self.factor.shape[1]))
        draws = standard_deviation * (draws @ self.factor.T)
        draws = draws.reshape(pair_count, 8, 3, 2, self.point_count)
        with_deviations, with_opposites = self.pair_fluxes(
            np.moveaxis(draws[:, :, :, 0, :], 2, 3), np.moveaxis(draws[:, :, :, 1, :], 2, 3)
        )
        growth = 0.5 * (np.asarray(with_deviations) + np.asarray(with_opposites))
        growth = growth - self.design_flux
        return (
            float(np.mean(growth)),
            float(np.std(growth, ddof=1)) / np.sqrt(pair_count),
            float(np.std(np.asarray(with_deviations), ddof=1)),
        )


def report_other_seeds(sampler: Sampler) -> None:
    """Print how far the mean of each of 40 other seeds is from its expected value.

    Parameters
    ----------
    sampler : Sampler
        The draws of section 16.2.
    """
    expected = 1.0e-6 * sampler.printed_sensitivity
    distances = []
    for seed in OTHER_SEEDS:
        mean, standard_error, _ = sampler.sample(seed, PAIR_COUNT, 1.0e-3)
        distances.append((mean - expected) / standard_error)
    distance = np.asarray(distances)
    write_line(f"{len(distance)} other seeds, {PAIR_COUNT} pairs each, in standard errors:")
    write_line(f"  mean {distance.mean():+.2f}, standard deviation {distance.std(ddof=1):.2f}")
    write_line(
        f"  largest {np.abs(distance).max():.2f}, beyond two: {int((np.abs(distance) > 2).sum())}"
    )


def report_standard_deviations(sampler: Sampler) -> None:
    """Print the mean growth of the flux over its second order, for larger deviations.

    Parameters
    ----------
    sampler : Sampler
        The draws of section 16.2.
    """
    write_line(f"seed 16, {LARGE_PAIR_COUNT} pairs, mean growth over sigma^2 c S:")
    for standard_deviation in STANDARD_DEVIATIONS:
        expected = standard_deviation**2 * sampler.printed_sensitivity
        mean, standard_error, spread = sampler.sample(16, LARGE_PAIR_COUNT, standard_deviation)
        write_line(
            f"  sigma {1e3 * standard_deviation:4.0f} mm: {mean / expected:.4f}"
            f" +- {standard_error / expected:.4f},"
            f" spread of one coil set {spread / expected:.1f} times the mean growth"
        )


def report_point_counts(cases: ModuleType) -> None:
    """Print the sensitivity against the number of points on a coil.

    Parameters
    ----------
    cases : ModuleType
        The module of ``tests/test_deviation.py``.
    """

    def sensitivity(point_count: int, correlation_angle: float) -> float:
        """Sensitivity of the coil set of section 16.2, dimensionless.

        Parameters
        ----------
        point_count : int
            Number of points on each coil.
        correlation_angle : float
            The correlation angle, in rad.

        Returns
        -------
        float
            The sensitivity.
        """
        return float(
            bforge.curve_set_deviation_sensitivity(
                cases.BASE_COILS,
                point_count,
                cases.BASE_CURRENTS,
                cases.FIELD_PERIODS,
                cases.ROTATING_ELLIPSE,
                *cases.ELLIPSE_GRID,
                correlation_angle,
            )
        )

    order = np.arange(1, 4000)
    for correlation_angle in CORRELATION_ANGLES:
        weight = 2.0 * np.exp(-0.5 * (order * correlation_angle) ** 2)
        converged = sensitivity(CONVERGED_POINT_COUNT, correlation_angle)
        write_line(
            f"angle {correlation_angle:.4f} rad: S = {converged:.6f} with"
            f" {CONVERGED_POINT_COUNT} points; difference, and share that the cut leaves out:"
        )
        for point_count in POINT_COUNTS:
            difference = abs(sensitivity(point_count, correlation_angle) - converged) / converged
            left_out = weight[(point_count - 1) // 2 :].sum() / (1.0 + weight.sum())
            write_line(f"  {point_count:3d} points: {difference:.1e}, {left_out:.1e}")


def report_coaxial_pair(cases: ModuleType) -> None:
    """Print the sensitivity of the coaxial pair against the number of points on a loop.

    Parameters
    ----------
    cases : ModuleType
        The module of ``tests/test_deviation.py``.
    """

    def sensitivity(point_count: int) -> float:
        """Sensitivity of the coaxial pair to rigid shifts, dimensionless.

        Parameters
        ----------
        point_count : int
            Number of points on each loop.

        Returns
        -------
        float
            The sensitivity.
        """
        return float(
            bforge.curve_set_deviation_sensitivity(
                cases.PAIR_COIL,
                point_count,
                [cases.PAIR_CURRENT],
                1,
                cases.TORUS,
                *cases.TORUS_GRID,
                np.inf,
            )
        )

    converged = sensitivity(PAIR_CONVERGED_POINT_COUNT)
    write_line(
        f"coaxial pair: S = {converged:.6f} with {PAIR_CONVERGED_POINT_COUNT} points; difference:"
    )
    for point_count in PAIR_POINT_COUNTS:
        difference = abs(sensitivity(point_count) - converged) / converged
        write_line(f"  {point_count:3d} points: {difference:.1e}")


def report_time(cases: ModuleType) -> None:
    """Print the time of one call for four coils in half a field period.

    Parameters
    ----------
    cases : ModuleType
        The module of ``tests/test_deviation.py``.
    """
    generator = np.random.default_rng(3)
    coils = np.stack(
        [
            cases.base_coil(
                np.pi * (coil + 0.5) / 8.0,
                0.03 * generator.standard_normal(3),
                0.03 * generator.standard_normal(3),
            )
            for coil in range(4)
        ]
    )
    currents = np.array([1.0e5, 1.1e5, 1.2e5, 1.3e5])
    start = time.perf_counter()
    bforge.curve_set_deviation_sensitivity(
        coils, 128, currents, 2, cases.ROTATING_ELLIPSE, 16, 16, cases.SOURCE_ANGLE
    ).block_until_ready()
    write_line(
        "four coils in half a field period of two, 128 points on a coil and 1024 points"
        f" of the boundary: {time.perf_counter() - start:.1f} s"
    )


def main() -> None:
    """Print the reports of section 16.3."""
    cases = load_test_cases()
    sampler = Sampler(cases)
    write_line(f"flux of the design {sampler.design_flux:.6f} m^2")
    write_line(f"c S = {sampler.printed_sensitivity:.6f}")
    report_other_seeds(sampler)
    report_standard_deviations(sampler)
    report_point_counts(cases)
    report_coaxial_pair(cases)
    report_time(cases)


if __name__ == "__main__":
    main()
