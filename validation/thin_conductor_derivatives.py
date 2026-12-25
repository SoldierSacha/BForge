"""Measure the digits that reverse mode loses in the self-field of a thin conductor.

The section ``validation-reverse-mode-of-a-thin-conductor`` of ``docs/validation.md`` has
the case. Run it from the root of the repository::

    uv run python validation/thin_conductor_derivatives.py

For ``curve_self_magnetic_field`` and ``curve_self_force_per_length`` on one coil about
2 m across, it takes the derivative of a weighted sum of the result along one change of
the curve in three ways: in forward mode, in reverse mode, and by a central difference
with a step of 1e-6 m. It prints the differences of the last two from the first, each
over the first, for conductor radii from 0.1 m down to 1 µm. It is no test: it imports
``bforge``.
"""

import sys
from collections.abc import Callable

import jax
import jax.numpy as jnp
import numpy as np

import bforge

# The coil: the constant, then the sine and the cosine of each order, in m.
CURVE = jnp.array(
    [
        [3.0, 0.1, 0.2],
        [0.0, 0.0, 1.0],
        [1.0, 0.1, 0.0],
        [0.1, 0.05, 0.0],
        [0.05, 0.1, 0.02],
    ]
)
POINT_COUNT = 64
COIL_CURRENT = 1.0e3
CONDUCTOR_RADII = (1.0e-1, 1.0e-2, 1.0e-3, 1.0e-4, 1.0e-5, 1.0e-6)
DIFFERENCE_STEP = 1.0e-6

SelfFunction = Callable[[jax.Array, int, float, float], jax.Array]


def report(line: str) -> None:
    """Write one line of the results."""
    sys.stdout.write(line + "\n")
    sys.stdout.flush()


def relative_errors(
    function: SelfFunction, conductor_radius: float, direction: jax.Array, weights: jax.Array
) -> tuple[float, float]:
    """Errors of reverse mode and of a central difference, each over the forward-mode value.

    The derivative is that of the sum of the result of ``function`` times ``weights``,
    along the change ``direction`` of the curve.
    """

    def weighted_sum(curve: jax.Array) -> jax.Array:
        """Sum of the result times the weights, in the units of the result."""
        return jnp.sum(weights * function(curve, POINT_COUNT, COIL_CURRENT, conductor_radius))

    forward = jax.jvp(weighted_sum, (CURVE,), (direction,))[1]
    reverse = jnp.vdot(jax.grad(weighted_sum)(CURVE), direction)
    difference = (
        weighted_sum(CURVE + DIFFERENCE_STEP * direction)
        - weighted_sum(CURVE - DIFFERENCE_STEP * direction)
    ) / (2.0 * DIFFERENCE_STEP)
    return float(reverse / forward - 1.0), float(difference / forward - 1.0)


def main() -> None:
    """Print the relative errors for both functions and every radius."""
    generator = np.random.default_rng(1)
    direction = jnp.asarray(generator.normal(size=CURVE.shape))
    weights = jnp.asarray(generator.normal(size=(POINT_COUNT, 3)))
    for function in (bforge.curve_self_magnetic_field, bforge.curve_self_force_per_length):
        report(function.__name__)
        for conductor_radius in CONDUCTOR_RADII:
            reverse_error, difference_error = relative_errors(
                function, conductor_radius, direction, weights
            )
            report(
                f"  radius {conductor_radius:.0e} m: reverse mode {reverse_error:+.1e}, "
                f"central difference {difference_error:+.1e}"
            )


if __name__ == "__main__":
    main()
