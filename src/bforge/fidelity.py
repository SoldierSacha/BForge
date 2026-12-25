"""The plant corrected from a coil set, and an optimum on which the two agree."""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import replace

import jax
import jax.numpy as jnp
import numpy as np
from jax import Array
from numpy.typing import ArrayLike, NDArray

from bforge.assembly import Assembly
from bforge.constants import MU_0
from bforge.magnets import _bar_field_factor
from bforge.optimization import (
    _DEFAULT_ITERATION_LIMIT,
    Constraint,
    OptimizationResult,
    _check_limits,
    optimize,
)

Corrections = Callable[[Mapping[str, ArrayLike]], Mapping[str, ArrayLike]]
"""A function from the inputs at a design to inputs of the models that hold there."""

_WINDING_PACK = ("winding_pack_width", "winding_pack_ratio")
# The results of a coil set that depend on its winding pack and that the plant models.
_MODELLED = ("peak_coil_field", "peak_force_per_length", "coil_set_inductance")
# The quantity of a coil set that the gap between the coils of the plant is taken from.
_GAP = "coil_coil_clearance"
# The inputs of the plant that are a quantity of the coil set as it is.
_REFERENCE_QUANTITIES = {
    "coil_count": "coil_count",
    "reference_major_radius": "major_radius",
    "reference_minor_radius": "minor_radius",
    "reference_plasma_surface_area": "plasma_surface_area",
    "reference_coil_major_radius": "coil_major_radius",
    "reference_coil_minor_radius": "coil_minor_radius",
    "reference_coil_current": "coil_current",
    "reference_magnetic_field_strength": "magnetic_field_strength",
    "reference_coil_plasma_distance": "coil_plasma_distance",
    "coil_plasma_distance_slope": "coil_plasma_distance_slope",
    "reference_winding_pack_width": "winding_pack_width",
    "reference_winding_pack_ratio": "winding_pack_ratio",
    "reference_peak_force_per_length": "peak_force_per_length",
    "reference_coil_set_inductance": "coil_set_inductance",
}
_DEFAULT_PASS_LIMIT = 10
# Largest move of a variable, over the distance between its limits, after which the design
# counts as unchanged: the distance within which `optimize` verifies a minimum.
_SETTLED_MOVE = 1.0e-7


def coil_set_reference(
    coils: Assembly,
    coil_values: Mapping[str, ArrayLike],
    major_radius: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    coil_case_thickness: ArrayLike,
    winding_pack_insulation_thickness: ArrayLike,
) -> dict[str, Array]:
    r"""Take the numbers that the plant's models of its magnets scale from off a coil set.

    The plant of `stellarator_plant` scales its coils from a reference point. This function
    gives that point, as 22 inputs of the plant, for the coils of a stellarator with the
    winding pack of a design, so that at that design the plant has the peak field, the
    largest force per length, the inductance, the current and the distance to the plasma
    of those coils and the gap between neighbouring ones, with their first derivatives.

    Parameters
    ----------
    coils : Assembly
        The coils, as `stellarator_coils` assembles them.
    coil_values : Mapping[str, ArrayLike]
        A value for each input of ``coils``, in the units of the input, at any size of the
        device and any current. The two sides of the winding pack may be left out: they are
        those of the design. Other names are ignored, so that the ``values`` of an
        `optimize` of the coils can be given.
    major_radius : ArrayLike
        Major radius of the plasma of the design, in m, a scalar. Zero gives ``nan`` or
        ``inf``.
    winding_pack_width : ArrayLike
        Radial width of the winding pack of the design, in m, a scalar. Zero gives ``nan``
        or ``inf``.
    winding_pack_ratio : ArrayLike
        Radial width of that winding pack over its toroidal width, dimensionless, a scalar.
    coil_case_thickness : ArrayLike
        Thickness of the case on one side of the winding pack of the design, in m, a scalar.
        It is not checked. It enters the three numbers of the gap alone, and only as its
        sum with ``winding_pack_insulation_thickness``: a negative sum takes from the
        winding pack, and those numbers have no meaning where a side that is left is not
        positive.
    winding_pack_insulation_thickness : ArrayLike
        Thickness of the insulation on one side of that winding pack, in m, a scalar. It is
        not checked either.

    Returns
    -------
    dict[str, Array]
        The inputs of `stellarator_plant`, by name, as scalars in SI units:
        ``coil_count``; ``reference_major_radius``, ``reference_minor_radius`` and
        ``reference_plasma_surface_area`` of the boundary; ``reference_coil_major_radius``,
        ``reference_coil_minor_radius``, ``reference_coil_current``,
        ``reference_magnetic_field_strength`` and ``reference_coil_plasma_distance`` of the
        coils, with ``coil_plasma_distance_slope``; ``reference_winding_pack_width`` and
        ``reference_winding_pack_ratio``, the winding pack at the size of the coils; and at
        that winding pack ``peak_field_offset``, ``peak_field_slope`` and
        ``peak_field_ratio_exponent``, ``reference_peak_force_per_length`` and
        ``peak_force_slope``, ``reference_coil_set_inductance`` and ``inductance_slope``;
        and for that winding pack inside its insulation and its case
        ``reference_coil_coil_distance``, ``coil_coil_gap_radial_slope`` and
        ``coil_coil_gap_toroidal_slope``.
        A number is ``nan`` where a quantity of the coils that it is taken from is, and the
        exponent is not finite where the peak field does not change with the width. So
        ``reference_magnetic_field_strength`` is ``nan`` where the coils have no magnetic axis
        near the centre line of their boundary, as `stellarator_coils` says. The plant then has
        no coil current for a field strength, and an `optimize_with_corrections` that is given
        these numbers ends after that pass, not converged.

    Raises
    ------
    ValueError
        If ``coils`` does not have the two sides of the winding pack among its inputs or
        one of the quantities that the numbers are taken from, or if an input of ``coils``
        has no value.

    Notes
    -----
    The winding pack is brought to the size :math:`\hat R` of the coils,
    :math:`\hat w = w \hat R / R` with the ratio :math:`\hat r = r`, and the coils are
    evaluated with it. By the law of Biot and Savart the field of a coil set goes as its
    currents over its size, so that the coils at the size and the current of the design need
    no evaluation of their own. With the peak field :math:`B`, the largest force per length
    :math:`f`, the inductance :math:`L`, the current :math:`\hat I`, the number of coils
    :math:`N` and the radii :math:`\hat R_c` and :math:`\hat a_c` of the coils, the numbers
    that are not taken as they are follow from the forms of `peak_coil_field`,
    `peak_force_per_length` and `coil_set_inductance` and their derivatives:

    .. math::

        a_2 = -\frac{\hat w^2}{P \hat R_c} \frac{\partial B}{\partial \hat w}, \qquad
        a_1 = \frac{1}{P} \left( B + \hat w \frac{\partial B}{\partial \hat w} \right),
        \qquad
        q = -\frac{\partial B / \partial \hat r}{\hat w \, \partial B / \partial \hat w}
            \frac{h(\hat r)}{h'(\hat r)}, \qquad
        P = \frac{\mu_0 N \hat I}{2 \pi (\hat R_c - \hat a_c)},

    .. math::

        \sigma_f = \frac{\hat w}{f} \frac{\partial f}{\partial \hat w}, \qquad
        \sigma_L = \frac{\hat w}{L} \frac{\partial L}{\partial \hat w},

    with :math:`h` the field of a straight bar that `peak_coil_field` takes. The derivatives
    of the force and of the inductance with respect to the ratio need no number: both
    quantities depend on the winding pack through one length, the geometric mean distance
    of the winding pack from itself [1]_.

    The gap between neighbouring coils is taken with their insulation and their cases on.
    With :math:`t` the sum of ``coil_case_thickness`` and
    ``winding_pack_insulation_thickness``, a coil of the design is a box of the sides
    :math:`w + 2 t` and :math:`w / r + 2 t`. At the size of the coils these are
    :math:`\hat t_r` and :math:`\hat t_t`, and :math:`\hat g` is the ``coil_coil_clearance``
    of the coils with a winding pack of those two sides. The numbers of `coil_coil_gap` are
    its two derivatives and the distance that they leave for coils without thickness:

    .. math::

        \sigma_r = \frac{\partial \hat g}{\partial \hat t_r}, \qquad
        \sigma_t = \frac{\partial \hat g}{\partial \hat t_t}, \qquad
        a = \hat g - \sigma_r \hat t_r - \sigma_t \hat t_t.

    The slopes are those at the places where the coils are closest, and change with the
    points that are sampled on a coil where several places are about as close.

    Away from the winding pack of the design the plant is an approximation to the coils:
    sections 20.2, 20.4 and 21 of ``docs/validation.md`` have how far off it is, and
    `optimize_with_corrections` takes the numbers again at each new design. The function can
    be differentiated and compiled by JAX, with ``coils`` held.

    References
    ----------
    .. [1] M. Landreman, S. Hurwitz and T. M. Antonsen, "Efficient calculation of
       self magnetic field, self-force, and self-inductance for electromagnetic
       coils. II. Rectangular cross-section", arXiv:2310.12087 (2023), Eqs. (12), (22)
       and (23).

    Examples
    --------
    Eight nearly circular coils of radius 1 m, for a design of ten times that size with winding
    packs 1 m wide inside a case of 0.08 m and an insulation of 0.02 m. Their centres wind about
    a circle of radius 3 m, once in each of two field periods, and they lean, which gives their
    field a magnetic axis:

    >>> import numpy as np
    >>> import bforge
    >>> circles = []
    >>> for angle in np.pi / 8 * np.array([1, 3]):
    ...     radial = np.array([np.cos(angle), np.sin(angle), 0])
    ...     toroidal, vertical = np.array([-radial[1], radial[0], 0]), np.array([0, 0, 1])
    ...     cosine, sine = np.cos(2 * angle), np.sin(2 * angle)
    ...     centre = (3 + 0.3 * cosine) * radial - 0.3 * sine * vertical
    ...     circles.append([centre, 0.5 * cosine * toroidal - vertical, radial])
    >>> boundary = [[[0, 0], [3, 0], [0.2, -0.3]], [[0, 0], [0.4, 0.4], [0, 0]]]
    >>> coils = bforge.stellarator_coils(2, 32, 3, boundary, 8, 3)
    >>> reference = bforge.coil_set_reference(
    ...     coils,
    ...     {
    ...         "coil_set_coefficients": circles,
    ...         "coil_currents": [1.0e5, 1.0e5],
    ...         "winding_pack_rotation": 0.0,
    ...         "tape_width": 0.004,
    ...         "smoothing_length": 1.0e-4,
    ...         "smoothing_force_per_length": 1.0,
    ...         "smoothing_field_strength": 1.0e-4,
    ...         "smoothing_strain": 1.0e-6,
    ...     },
    ...     30.0,
    ...     1.0,
    ...     1.2,
    ...     0.08,
    ...     0.02,
    ... )
    >>> print(f"{float(reference['coil_count']):.4f}")
    8.0000
    >>> bool(np.isfinite(reference["reference_magnetic_field_strength"]))
    True
    >>> print(f"{float(reference['reference_winding_pack_width']):.4f}")
    0.1000
    """
    known = {*coils.inputs, *coils.outputs}
    absent = [name for name in _WINDING_PACK if name not in coils.inputs]
    absent += [
        name
        for name in dict.fromkeys((*_REFERENCE_QUANTITIES.values(), *_MODELLED, _GAP))
        if name not in known
    ]
    if absent:
        raise ValueError(f"the coils do not have: {', '.join(dict.fromkeys(absent))}")
    coil_inputs = {
        name: jnp.asarray(value, dtype=jnp.float64)
        for name, value in coil_values.items()
        if name in coils.inputs and name not in _WINDING_PACK
    }

    def _reference(
        inputs: dict[str, Array], radius: Array, width: Array, ratio: Array, cover: Array
    ) -> dict[str, Array]:
        """Take the numbers at one design, as one function that JAX compiles.

        Parameters
        ----------
        inputs : dict[str, Array]
            The inputs of the coils but for the winding pack, each in its units.
        radius : Array
            Major radius of the design, in m, a scalar.
        width : Array
            Radial width of its winding pack, in m, a scalar.
        ratio : Array
            Ratio of the sides of its winding pack, dimensionless, a scalar.
        cover : Array
            Thickness of the insulation and the case on one side of that winding pack, in
            m, a scalar.

        Returns
        -------
        dict[str, Array]
            The inputs of the plant by name, in SI units.
        """

        def _modelled(winding_pack: Array) -> tuple[Array, dict[str, Array]]:
            """Evaluate the coils with a winding pack.

            Parameters
            ----------
            winding_pack : Array
                Its width, in m, and its ratio, dimensionless, of shape ``(2,)``.

            Returns
            -------
            tuple[Array, dict[str, Array]]
                The peak field, in T, the largest force per length, in N/m, and the
                inductance, in H, of shape ``(3,)``, and every quantity of the coils.
            """
            quantities = coils.evaluate(
                {**inputs, **dict(zip(_WINDING_PACK, winding_pack, strict=True))}
            )
            return jnp.stack([quantities[name] for name in _MODELLED]), quantities

        def _gap(sides: Array) -> tuple[Array, Array]:
            """Evaluate the gap between the coils with a winding pack of given sides.

            Parameters
            ----------
            sides : Array
                The radial and the toroidal side, in m, of shape ``(2,)``.

            Returns
            -------
            tuple[Array, Array]
                The gap between the winding packs, in m, a scalar, twice: once to be
                differentiated and once to be returned beside its derivatives.
            """
            pack = (sides[0], sides[0] / sides[1])
            gap = coils.evaluate({**inputs, **dict(zip(_WINDING_PACK, pack, strict=True))})[_GAP]
            return gap, gap

        # The size of the coils does not depend on their winding pack.
        coil_size = _modelled(jnp.stack([width, ratio]))[1]["major_radius"]
        coil_width = width * coil_size / radius
        derivatives, quantities = jax.jacfwd(_modelled, has_aux=True)(
            jnp.stack([coil_width, ratio])
        )
        # Each change of the width over the width, and of the ratio over the ratio.
        field_change, force_change, inductance_change = coil_width * derivatives[:, 0]
        bar_factor, bar_factor_derivative = jax.jvp(
            _bar_field_factor, (ratio,), (jnp.ones_like(ratio),)
        )
        toroid_field = (
            MU_0
            * quantities["coil_count"]
            * quantities["coil_current"]
            / (2.0 * jnp.pi * (quantities["coil_major_radius"] - quantities["coil_minor_radius"]))
        )
        # The winding pack inside its insulation and its case, at the size of the coils.
        box = (jnp.stack([width, width / ratio]) + 2.0 * cover) * coil_size / radius
        gap_slopes, gap = jax.jacfwd(_gap, has_aux=True)(box)
        return {
            **{name: quantities[quantity] for name, quantity in _REFERENCE_QUANTITIES.items()},
            "peak_field_offset": (quantities["peak_coil_field"] + field_change) / toroid_field,
            "peak_field_slope": -field_change
            * coil_width
            / (toroid_field * quantities["coil_major_radius"]),
            "peak_field_ratio_exponent": -derivatives[0, 1]
            / field_change
            * bar_factor
            / bar_factor_derivative,
            "peak_force_slope": force_change / quantities["peak_force_per_length"],
            "inductance_slope": inductance_change / quantities["coil_set_inductance"],
            "reference_coil_coil_distance": gap - gap_slopes @ box,
            "coil_coil_gap_radial_slope": gap_slopes[0],
            "coil_coil_gap_toroidal_slope": gap_slopes[1],
        }

    reference: dict[str, Array] = jax.jit(_reference)(
        coil_inputs,
        jnp.asarray(major_radius, dtype=jnp.float64),
        jnp.asarray(winding_pack_width, dtype=jnp.float64),
        jnp.asarray(winding_pack_ratio, dtype=jnp.float64),
        jnp.asarray(coil_case_thickness, dtype=jnp.float64)
        + jnp.asarray(winding_pack_insulation_thickness, dtype=jnp.float64),
    )
    return reference


def optimize_with_corrections(
    assembly: Assembly,
    minimize: str,
    variables: Mapping[str, tuple[ArrayLike, ArrayLike]],
    *,
    corrections: Corrections,
    fixed: Mapping[str, ArrayLike] | None = None,
    constraints: Sequence[Constraint] = (),
    start: Mapping[str, ArrayLike] | None = None,
    iteration_limit: int = _DEFAULT_ITERATION_LIMIT,
    pass_limit: int = _DEFAULT_PASS_LIMIT,
) -> OptimizationResult:
    """Minimize a quantity with models that are corrected at each optimum until it stays.

    The models of an assembly can be fast approximations to others that are slow, as those
    of the plant are to a coil set. In each pass the approximations are corrected at the
    design that the last pass left, so that they are right there, and `optimize` finds the
    optimum of the corrected assembly. A design that a pass leaves where it was is one at
    which the corrected models are right.

    Parameters
    ----------
    assembly : Assembly
        The fast models, as `stellarator_plant` assembles them.
    minimize : str
        Name of the quantity to minimize, as for `optimize`.
    variables : Mapping[str, tuple[ArrayLike, ArrayLike]]
        The inputs to vary, each with its lower and upper limit, as for `optimize`.
    corrections : Callable[[Mapping[str, ArrayLike]], Mapping[str, ArrayLike]]
        Function that takes the inputs at a design by name, those of ``fixed`` and one value
        for each variable, and returns the inputs of the models that hold there. For a plant
        and a coil set it calls `coil_set_reference` with the major radius and the winding
        pack of the design. Each value replaces that of ``fixed``, and a name that is not
        an input of the assembly is ignored.
    fixed : Mapping[str, ArrayLike], optional
        The value of every other input, in the units of the input. Those that
        ``corrections`` gives may be left out.
    constraints : Sequence[Constraint], optional
        Relations the optimum must satisfy, as for `optimize`.
    start : Mapping[str, ArrayLike], optional
        The first design: where each variable starts, as for `optimize`. The default is the
        middle of the limits of each entry.
    iteration_limit : int, optional
        Largest number of iterations in each pass, as for `optimize`.
    pass_limit : int, optional
        Largest number of passes. At least one is made.

    Returns
    -------
    OptimizationResult
        The result of the last pass, with the corrected inputs among its ``values``. It is
        ``converged`` only if that pass converged and moved no variable by more than 1e-7
        of the distance between its limits, and its multipliers are zero unless it is.
        ``iteration_count`` is the sum over the passes, and ``message`` says how many there
        were and how far the last one moved.

    Raises
    ------
    ValueError
        As `optimize` raises it, and if ``corrections`` gives a value for a variable.

    Notes
    -----
    Where a pass leaves the design where it was, and the corrected models have the values
    and the first derivatives of the slow ones there, every constraint and the minimized
    quantity have the same value and the same gradient with either. The multipliers that
    balance the gradients of the one problem then balance those of the other, so that the
    design meets the first-order conditions for a constrained minimum, Theorem 12.1 of
    [1]_, with the slow models as well. Equations (2) and (3) of [2]_ require the same two
    equalities of a corrected model. The second-order conditions are tested for the
    corrected models alone, and their second derivatives differ from those of the slow
    ones: to have them tested, give the result as the ``start`` of an `optimize` of an
    assembly with the slow models.

    The method of [2]_ also limits how far each pass may go, with a trust region, so that
    it can be shown to converge. This loop does not. It can fail to settle, and is then not
    converged. It does so where the minimized quantity is least at a design at which the
    corrections change abruptly, as the slope of the force does where the largest force moves
    from one coil to another. Where a constraint holds the optimum at such a design, it
    settles (section 20.6 of ``docs/validation.md``). The passes end at the first that moves
    no variable by more than that 1e-7, converged or not, and at ``pass_limit``.

    Section 20.3 of ``docs/validation.md`` compares the loop with optima that are known
    otherwise.

    The models run under JAX, but the optimizer does not: this function cannot itself be
    differentiated or compiled, as `optimize` cannot.

    References
    ----------
    .. [1] J. Nocedal and S. J. Wright, "Numerical Optimization", 2nd ed., Springer
       (2006), Theorem 12.1. DOI 10.1007/978-0-387-40065-5
    .. [2] N. M. Alexandrov, E. J. Nielsen, R. M. Lewis and W. K. Anderson, "First-order
       model management with variable-fidelity physics applied to multi-element airfoil
       optimization", AIAA 2000-4886 (2000), Eqs. (2) and (3).

    Examples
    --------
    The least of ``cosh(x - 1) + x / 2``, with a parabola in the place of the hyperbolic
    cosine that is given its value and its slope at each new point:

    >>> import math
    >>> import bforge
    >>> parabola = bforge.assemble({
    ...     "total": lambda x, point, value, slope: (
    ...         value + slope * (x - point) + (x - point) ** 2 / 2 + x / 2
    ...     ),
    ... })
    >>> result = bforge.optimize_with_corrections(
    ...     parabola,
    ...     "total",
    ...     {"x": (-2.0, 2.0)},
    ...     corrections=lambda design: {
    ...         "point": design["x"],
    ...         "value": math.cosh(design["x"] - 1),
    ...         "slope": math.sinh(design["x"] - 1),
    ...     },
    ... )
    >>> result.converged
    True
    >>> round(float(result.values["x"]), 6) == round(1 - math.asinh(0.5), 6)
    True
    """
    fixed_values, start_values = dict(fixed or {}), dict(start or {})
    _check_limits(variables, start_values)
    limits = {
        name: np.broadcast_arrays(*(np.asarray(limit, dtype=np.float64) for limit in pair))
        for name, pair in variables.items()
    }
    design: dict[str, NDArray[np.float64]] = {
        name: np.array(np.broadcast_to(start_values.get(name, 0.5 * (lower + upper)), lower.shape))
        for name, (lower, upper) in limits.items()
    }

    iteration_count, pass_count = 0, 0
    while True:
        corrected = corrections({**fixed_values, **design})
        result = optimize(
            assembly,
            minimize,
            variables,
            fixed={
                **fixed_values,
                **{name: value for name, value in corrected.items() if name in assembly.inputs},
            },
            constraints=constraints,
            start=design,
            iteration_limit=iteration_limit,
        )
        iteration_count += result.iteration_count
        pass_count += 1
        # An optimum on a limit can be a rounding error outside it, where no pass can start.
        optimum = {
            name: np.clip(np.asarray(result.values[name]), lower, upper)
            for name, (lower, upper) in limits.items()
        }
        move = _largest_move(design, optimum, limits)
        design = optimum
        if pass_count >= pass_limit or move <= _SETTLED_MOVE:
            break

    converged = result.converged and move <= _SETTLED_MOVE
    return replace(
        result,
        converged=converged,
        multipliers=result.multipliers if converged else (0.0,) * len(constraints),
        multiplier_ranges=(
            result.multiplier_ranges if converged else ((0.0, 0.0),) * len(constraints)
        ),
        iteration_count=iteration_count,
        message=(
            f"{result.message} (pass {pass_count}, which moved a variable by at most {move:.1e} "
            "of the distance between its limits)"
        ),
    )


def _largest_move(
    design: Mapping[str, NDArray[np.float64]],
    optimum: Mapping[str, NDArray[np.float64]],
    limits: Mapping[str, Sequence[NDArray[np.float64]]],
) -> float:
    """Measure how far a pass has moved the design.

    Parameters
    ----------
    design : Mapping[str, NDArray[np.float64]]
        Every variable before the pass, in its units.
    optimum : Mapping[str, NDArray[np.float64]]
        Every variable after it.
    limits : Mapping[str, Sequence[NDArray[np.float64]]]
        The lower and the upper limit of each variable, of its shape.

    Returns
    -------
    float
        The largest change of an entry over the distance between its limits, dimensionless,
        among the entries whose limits differ.
    """
    moves = [
        np.abs(optimum[name] - design[name])[lower < upper] / (upper - lower)[lower < upper]
        for name, (lower, upper) in limits.items()
    ]
    return float(np.max(np.concatenate(moves)))
