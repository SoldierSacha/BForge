"""The models of the coils of a stellarator, assembled into one."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._axis import magnetic_axis
from bforge._guard import guarded, none_is_nan
from bforge._smooth import smooth_maximum, smooth_minimum
from bforge._validation import (
    as_scalar_grid,
    as_scalar_set,
    as_surface_coefficients,
    as_vector_sets,
)
from bforge.assembly import Assembly, ModelFunction, assemble
from bforge.bend_radius import curve_bend_radius, winding_pack_bend_radius
from bforge.clearance import (
    _first_coils_clearance,
    _first_coils_distance,
    curve_set_plasma_distance,
    winding_pack_set_plasma_clearance,
)
from bforge.coil_set import (
    _coil_set,
    _first_coils_field_strength,
    _first_coils_force_per_length,
    curve_set_magnetic_field,
)
from bforge.curve import _curve_derivative, _norm, curve_length, curve_speed_variance
from bforge.flux import relative_squared_flux, squared_flux
from bforge.inductance import coil_set_magnetic_energy, winding_pack_inductance_matrix
from bforge.magnets import peak_winding_pack_stress
from bforge.surface import (
    _average_radii,
    surface_element_area,
    surface_normal,
    surface_position,
)
from bforge.symmetry import symmetric_coil_currents, symmetric_coil_set
from bforge.tape import tape_strain
from bforge.winding_pack import _regularization_length

# Compiled once for each shape of the coils, number of their points and number of field
# periods, and not at each call.
_compiled_magnetic_axis = jax.jit(magnetic_axis, static_argnums=(1, 3))


@dataclass(frozen=True)
class _Grid:
    """The numbers that set the shapes of the models of the coils."""

    field_period_count: int
    """Number of field periods."""
    point_count: int
    """Number of points on each coil."""
    side_point_count: int
    """Number of places on each side of a cross-section."""


@dataclass(frozen=True)
class _Boundary:
    """The points of the plasma boundary in half a field period."""

    position: Array
    """The points, in m, of shape ``(P, 3)``."""
    normal: Array
    """Unit normal at each point, dimensionless, of shape ``(P, 3)``."""
    element_area: Array
    """Area that each point stands for, in m^2, of shape ``(P,)``."""
    target_normal_field: Array | None
    """Normal field that the coils are to have at each point, in T, of shape ``(P,)``."""
    centre_line: Array
    """The terms of the series of the poloidal order 0, in m, of shape ``(2N + 1, 2)``."""
    minor_radius: Array
    """Average minor radius, in m, a scalar."""
    growth: Array
    """Derivative of each point with respect to the minor radius, of shape ``(P, 3)``."""


def stellarator_coils(
    field_period_count: int,
    point_count: int,
    side_point_count: int,
    plasma_surface_coefficients: ArrayLike,
    poloidal_point_count: int,
    toroidal_point_count: int,
    target_normal_field: ArrayLike | None = None,
    extra_models: Mapping[str, ModelFunction] | None = None,
) -> Assembly:
    r"""Assemble the models of the coils of a stellarator.

    The assembly goes from the coils of half a field period to what a design asks of
    the coils of the whole stellarator: the field that they leave across the plasma
    boundary, their length, the loads on their conductors and the room between them.
    It is to a coil set what `stellarator_plant` is to the plant, and its quantities
    have the names of the plant's, so that `optimize` takes the same constraints.

    The inputs are those of the ``C`` coils of half a field period: their centre
    lines ``coil_set_coefficients``, in m and of shape ``(C, M, 3)``, their currents
    ``coil_currents``, in A and of shape ``(C,)``, the sides and the rotation of
    their rectangular winding packs, ``winding_pack_width`` in m,
    ``winding_pack_ratio`` and ``winding_pack_rotation``, in rad and a scalar or of
    shape ``(C, N)``, the width ``tape_width`` of the tape they are wound of, in m,
    and four scales of the smooth minima and maxima below: ``smoothing_length`` in m,
    ``smoothing_force_per_length`` in N/m, ``smoothing_field_strength`` in T and
    ``smoothing_strain``. `symmetric_coil_set` and `symmetric_coil_currents` make the
    :math:`2 N_p C` coils of the stellarator of them, and the winding pack of an image
    has the rotation of that of its coil at each curve parameter.

    The quantities are scalars:

    - ``squared_flux``, in T^2 m^2, and ``relative_squared_flux``, in m^2:
      `squared_flux` and `relative_squared_flux` of the field of all the coils,
      `curve_set_magnetic_field`, over the whole boundary, which is :math:`2 N_p`
      times their sum over the points of half a field period;
    - ``coil_set_length``, in m: the sum of `curve_length` of the coils given, which
      are those of half a field period;
    - ``speed_variance``, dimensionless: the mean of `curve_speed_variance` of the
      coils given;
    - ``peak_force_per_length``, in N/m: the smooth maximum, over the points of the
      coils given, of the magnitude of `winding_pack_set_force_per_length`;
    - ``peak_winding_pack_stress``, in Pa: the plant's `peak_winding_pack_stress` of
      that force;
    - ``peak_coil_field``, in T: the smooth maximum of the field strength over every
      place that `winding_pack_set_peak_field` samples on the coils given;
    - ``stored_magnetic_energy``, in J: `coil_set_magnetic_energy` of all the coils,
      with the matrix of `winding_pack_inductance_matrix`;
    - ``peak_tape_strain``, dimensionless: the smooth maximum of `tape_strain` over
      the points of the coils given;
    - ``coil_coil_distance`` and ``coil_coil_clearance``, in m: the smooth minima of
      `curve_set_coil_distance` and of `winding_pack_set_coil_clearance`, from each
      coil given to every other coil of the stellarator;
    - ``coil_plasma_distance`` and ``coil_plasma_clearance``, in m:
      `curve_set_plasma_distance` and `winding_pack_set_plasma_clearance` from the
      points of the boundary in half a field period to all the coils;
    - ``bend_radius`` and ``turn_bend_radius``, in m: the smooth minima of
      `curve_bend_radius` and of `winding_pack_bend_radius` over the coils given;
    - ``closed_line_residue``, dimensionless: the residue of the closed field line near the
      centre line of the boundary, which says whether that line is the magnetic axis. On
      an axis it is :math:`\sin^2(\pi \iota / N_p)` with the rotational transform
      :math:`\iota` there;
    - ``magnetic_field_strength``, in T: the mean strength of the field of all the coils
      along their magnetic axis;
    - ``coil_current``, in A, the largest magnitude of a current in ``coil_currents``, and
      ``coil_count``, the number :math:`2 N_p C` of all the coils;
    - ``coil_set_inductance``, in H: twice ``stored_magnetic_energy`` over the square of
      ``coil_current``. Where the currents of all the coils have the same magnitude, that
      is the sum of the inductance matrix with the signs of both currents on each entry;
    - ``major_radius`` and ``minor_radius``, in m, and ``plasma_surface_area``, in m^2, of
      the plasma boundary;
    - ``coil_major_radius``, in m, the mean distance of the centroids of the coils from the
      ``z`` axis, and ``coil_minor_radius``, in m, the mean distance of a coil from its
      centroid. A distance is not differentiable where it is zero, as for a centroid on
      the ``z`` axis and for a point of a coil on its centroid, and its derivative is
      taken as zero there;
    - ``coil_plasma_distance_slope``, dimensionless: the derivative of
      ``coil_plasma_distance`` with respect to ``minor_radius``, with the coils held.

    The last ten are those that the plant needs of a coil set: `coil_set_reference` takes
    from them the numbers that its models scale from.

    Parameters
    ----------
    field_period_count : int
        Number :math:`N_p` of field periods of the stellarator. Zero leaves no coil
        and gives ``nan`` for the two squared fluxes, for the strength of the field, for
        the residue and for the sizes of the boundary, and a negative value has no
        meaning.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil, at which the
        quantities along a coil are taken and over which every integral along a coil
        is summed. A value below 1 leaves no point on a coil: the squared flux is then
        that of no field, and every other quantity that the shape of a coil enters is
        ``nan`` or infinite.
    side_point_count : int
        Number ``S`` of places on each of the four sides of a cross-section at which
        the field is sampled and from which the clearance between two coils is taken.
        A value below 2 takes the four corners, each once.
    plasma_surface_coefficients : ArrayLike
        Fourier coefficients of the plasma boundary, in m, of shape
        ``(M + 1, 2N + 1, 2)``, as `surface_position` takes them.
    poloidal_point_count : int
        Number of poloidal angles of the points of the boundary, as
        `surface_position` takes it.
    toroidal_point_count : int
        Number of toroidal angles of the points of the boundary in half a field
        period, as `surface_position` takes it.
    target_normal_field : ArrayLike | None, optional
        Normal component that the field of the coils is to have at each point of
        `surface_position`, in T, of shape ``(P,)``, for ``squared_flux``. Without it
        the target is zero. ``relative_squared_flux`` has no target.
    extra_models : Mapping[str, ModelFunction], optional
        Models to add to those of the coils, by the name of the quantity each
        computes, as for `stellarator_plant`. A model named after a quantity of the
        coils replaces its model.

    Returns
    -------
    Assembly
        The coils. Its ``inputs`` and ``outputs`` are the quantities named above, in
        SI units. No coils give no field: a squared flux of zero without a target, a
        largest current of zero, and ``nan`` for the relative squared flux, the strength of
        the field, the residue, the inductance, the variance of the speed and the two radii
        of the coils. Coils without a current give ``nan`` for the first four of these.
        The strength of the field is ``nan``, and its derivatives are zero, where the closed
        line near the centre line of the boundary is no magnetic axis. The lines beside it run
        away from it where the residue is below 0 or from 1 on. A residue of zero, to within
        2.5e-7, does not tell whether they turn about it, and the strength is ``nan`` there
        too. That is the residue without rotational transform, as between circular coils in
        planes through the ``z`` axis with their centres at the height zero, and with a
        transform that is a multiple of the number of field periods. The strength and the
        residue are ``nan``, with derivatives of zero, where no closed line is found within
        the minor radius of the centre line, as between loops about the ``z`` axis, and where
        the points of the line do not resolve the field along it: close to a coil, and between
        many evenly spaced circles, where the field changes by ripple alone.
        A quantity is ``nan`` or ``inf`` where a function that it is taken from is.
        The force on a point of a coil is not differentiable where it is zero, as on a
        coil without a current: its derivative is taken as zero there, and the largest
        force has the derivative of the forces on the other points.

    Raises
    ------
    ValueError
        If ``plasma_surface_coefficients`` does not have shape
        ``(M + 1, 2N + 1, 2)``, if ``target_normal_field`` does not have one value
        for each point of the boundary, or if an extra model has positional-only or
        variadic parameters or makes models need each other's quantities in a loop.
        Evaluating the assembly raises it if ``coil_set_coefficients`` does not have
        shape ``(C, M, 3)``, ``coil_currents`` does not have shape ``(C,)`` for the
        same number of coils, or ``winding_pack_rotation`` is neither a scalar nor
        of a shape that broadcasts to ``(C, N)``.

    Notes
    -----
    **The whole from half a field period.** The coils and their field have the
    symmetry of a stellarator and :math:`N_p` field periods, Eqs. (332) to (334) of
    [1]_, so every image of a coil bears what its coil bears, and the largest force,
    field and strain and the smallest gap of the stellarator are those of the coils
    given. The relative squared flux through the boundary, the integral of Eq. (4) of
    [2]_, is :math:`2 N_p` times that through the part of it in half a field period.
    So is the squared flux, which is that integral without the division by the field
    strength, where the target has the symmetry of the normal component of such a
    field: the same at the image of a point under a turn by a field period, and
    opposite at its image under the half turn about the ``x`` axis. The target is
    given on half a field period and is taken to be so elsewhere.

    **Smooth maxima and minima.** A largest value is the Kreisselmeier-Steinhauser
    function of the sampled values :math:`g_k` with the scale :math:`s`, Eq. (3) of
    [3]_ with :math:`1 / s` for its multiplier,

    .. math::

        g_\mathrm{smooth} = s \ln \sum_{k=1}^{K} e^{g_k / s}, \qquad
        g_\mathrm{max} \le g_\mathrm{smooth} \le g_\mathrm{max} + s \ln K,

    with the bound of its Eq. (6): the result is at least the largest sampled value,
    so that a limit on it holds for every sample. The scale is
    ``smoothing_force_per_length``, ``smoothing_field_strength`` or
    ``smoothing_strain``, and :math:`K` is :math:`C N` for the force and the strain
    and :math:`4 S C N` for the field. The offset :math:`s \ln K` grows with the
    number of samples, so a finer grid needs a smaller scale to keep it. The smallest
    gaps and radii are the smooth minima of the functions that give them, with
    ``smoothing_length``, which lie below the smallest sample by at most as much.
    Each quantity holds where the function it is taken from does, and those functions
    say what their samples miss.

    **The magnetic axis** is the closed line of the field of the coils alone, without the
    currents of the plasma, that the lines beside it turn about. A line follows Eq. (13) of
    [4]_. Newton's method finds a closed one that is its own image under the symmetry of a
    stellarator, from the centre line of the boundary, which is its series with the poloidal
    order 0 alone. What the lines beside it do is in the map :math:`M` that takes them
    through one field period, and in its residue, Eq. (1.29) of [8]_,

    .. math::

        \frac{2 - \mathrm{Tr}\, M}{4},

    which is between 0 and 1 where they turn about the closed line. The strength is averaged
    over the length of the axis, as Eq. (35) of [5]_ averages the toroidal field, so that by
    Ampère's law, Eq. (5.57) of [6]_, it is

    .. math::

        B = \frac{\mu_0}{\ell} \left| \sum_i I_i \right|

    for an axis of length :math:`\ell` along the field, with the current of every coil that
    it passes through counted in the same sense.

    The closed line found is usually the nearest to the centre line, and not always. The
    strength can be ``nan`` for coils that have an axis: where a hyperbolic line, from which
    the lines beside it run away, is nearer to the centre line than the axis; where the axis
    is far from the centre line for the minor radius; where it passes close to a coil; where
    the transform is within :math:`1.6 \times 10^{-4} N_p` of a multiple of :math:`N_p`, zero
    among them; and where two axes are the image of each other. Section 20.8 of
    ``docs/validation.md`` compares the search with the closed lines of coils drawn at random.
    The residue is that of lines infinitely close to the axis. Near 0.75, a third of a turn in
    a field period, lines a little further from it may not turn about it.

    **Asking for an axis.** `optimize` ends at once, not converged, where a constraint takes
    the strength of the field and the start has no axis. Circular coils in planes through the
    ``z`` axis with their centres at the height zero have none. Minimizing
    ``relative_squared_flux`` alone for some iterations gives coils an axis, if they are free
    to follow the boundary, and the strength can be asked for from there (section 20.7 of
    ``docs/validation.md``). From coils with an axis, the search of `optimize` counts a
    strength of ``nan`` as a constraint that is violated without bound, whatever the relation
    of the constraint, and shortens a step that ends on coils without an axis, to 1e-10 of
    the step at the least. Where it still ends on such coils, the result is not converged.

    A design can also ask for an axis with two constraints on ``closed_line_residue``, whose
    ``nan`` counts in the same way: `at_least` a number above 0 and `at_most` one below 1.
    The first alone is met by a residue above 1 as well, so that a search can converge on a
    hyperbolic line, where the strength is ``nan``. The lower bound :math:`\sin^2(\pi \iota
    / N_p)` asks for a rotational transform of at least :math:`\iota`, for an :math:`\iota`
    of up to :math:`N_p / 2`. There the residue is 1, and beyond it the residue falls as the
    transform rises. At the circular coils named above such constraints give a search no
    direction, because the residue is zero there or ``nan`` and its first derivatives are
    zero. A search from such coils can end without an axis.

    **The sizes.** The radii of the boundary are those of the circular torus with the same
    volume and the same mean area of the cross-sections at each toroidal angle,

    .. math::

        a = \sqrt{\bar{A} / \pi}, \qquad R = \frac{V}{2 \pi^2 a^2},

    as in SIMSOPT [7]_, and the area of the boundary is the sum over the points given. The
    centroid of a coil and the mean distance from it have the length along the coil as the
    weight, and the two radii are the means over the coils: [5]_ calls its minor radius of
    the coils an average, without saying which. For the slope of the distance to the
    plasma, which Eq. (58) of [5]_ takes, each cross-section grows about the centre line of
    the boundary without changing its shape. It is the slope at the closest place alone:
    where several are about as close, a finer grid can find another of them and another
    slope (section 20.4 of ``docs/validation.md``).

    **The origin of the curve parameter.** Shifting the origin of the parameter of a
    coil changes its coefficients and not the coil, so that no quantity here changes
    along that direction, and `optimize` cannot verify a minimum there. Hold one
    coefficient of the first harmonic of each coil, with equal limits, to take the
    direction away: a sine coefficient of a coordinate whose cosine coefficient is not
    zero, or the reverse, since the shift changes each in proportion to the other.

    A coil of a higher order has further directions of that kind, two for each
    harmonic by which its parameter can run unevenly along it, along which it changes
    its shape only at a higher order. A search drifts along them and can end beside
    the minimum: bound ``speed_variance`` to keep them short. Section 18.2 of
    ``docs/validation.md`` has a coil of order 2 with and without that bound, and
    what `optimize` reports of each.

    **What is left out.** The target applies to ``squared_flux`` alone. The length is
    that of the coils given, and not of the :math:`2 N_p` times as many of the
    stellarator. The plant's margin against the critical current and its protection
    against a quench are no models of the coils, since they need a conductor: add
    `rebco_temperature_margin`, `dump_time` and `quench_current_density_limit` as
    extra models, which take ``peak_coil_field`` and ``stored_magnetic_energy`` from
    here. Section 18 of ``docs/validation.md`` compares the assembly with the
    functions it joins and has it recover circular coils from their own field, and section
    20.1 compares the residue and the last ten quantities with closed forms, with a field
    line followed by SciPy and with SIMSOPT.

    References
    ----------
    .. [1] L.-M. Imbert-Gérard, E. J. Paul and A. M. Wright, "An introduction to
       stellarators: from magnetic fields to symmetries and optimization",
       arXiv:1908.05360 (2020), Eqs. (332) to (334).
    .. [2] C. Zhu, S. R. Hudson, Y. Song and Y. Wan, "New method to design
       stellarator coils without the winding surface", Nucl. Fusion 58, 016008
       (2018), DOI 10.1088/1741-4326/aa8e0a, arXiv:1705.02333, Eq. (4).
    .. [3] G. A. Wrenn, "An indirect method for numerical optimization using the
       Kreisselmeier-Steinhauser function", NASA Contractor Report 4220 (1989),
       Eqs. (3) and (6), https://ntrs.nasa.gov/citations/19890007408.
    .. [4] H. Frerichs, "FLARE: field line analysis and reconstruction for 3D plasma
       boundary modeling", Nucl. Fusion 64, 106034 (2024), arXiv:2402.05225, Eq. (13).
    .. [5] J. Lion et al., "A general stellarator version of the systems code PROCESS",
       Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf, Eqs. (35), (39) and
       (58).
    .. [6] D. J. Griffiths, "Introduction to Electrodynamics", 4th ed., Pearson (2013),
       Eq. (5.57).
    .. [7] M. Landreman et al., "SIMSOPT: A flexible framework for stellarator
       optimization", J. Open Source Softw. 6, 3525 (2021), DOI 10.21105/joss.03525,
       ``Surface.minor_radius`` and ``Surface.major_radius`` in
       ``src/simsopt/geo/surface.py``, https://github.com/hiddenSymmetries/simsopt.
    .. [8] S. R. Hudson, thesis, Australian National University (1997), Eqs. (1.28) and
       (1.29).

    Examples
    --------
    One circular coil of radius 1 m, 0.8 m above the plane of a torus of major radius
    1 m and minor radius 0.3 m, with one field period. The symmetry adds the same coil
    0.8 m below it:

    >>> import bforge
    >>> torus = [[[1.0, 0.0]], [[0.3, 0.3]]]
    >>> coils = bforge.stellarator_coils(1, 32, 3, torus, 8, 4)
    >>> "coil_set_coefficients" in coils.inputs
    True
    >>> quantities = coils.evaluate({
    ...     "coil_set_coefficients": [[[0, 0, 0.8], [0, 1, 0], [1, 0, 0]]],
    ...     "coil_currents": [1.0e5],
    ...     "winding_pack_width": 0.06,
    ...     "winding_pack_ratio": 1.5,
    ...     "winding_pack_rotation": 0.0,
    ...     "tape_width": 0.004,
    ...     "smoothing_length": 1.0e-6,
    ...     "smoothing_force_per_length": 1.0e-3,
    ...     "smoothing_field_strength": 1.0e-6,
    ...     "smoothing_strain": 1.0e-9,
    ... })
    >>> print(f"{float(quantities['coil_set_length']):.4f}")
    6.2832
    >>> print(f"{float(quantities['coil_coil_distance']):.4f}")
    1.6000
    """
    surface = (
        plasma_surface_coefficients,
        field_period_count,
        poloidal_point_count,
        toroidal_point_count,
    )
    position = surface_position(*surface)
    major_radius, minor_radius = _average_radii(plasma_surface_coefficients, field_period_count)
    coefficients = as_surface_coefficients(
        plasma_surface_coefficients, "plasma_surface_coefficients"
    )
    # A point is the sum of the centre line, which keeps its place, and of the terms of
    # the other poloidal orders, which grow with the minor radius.
    cross_sections = surface_position(coefficients.at[:1].set(0.0), *surface[1:])
    boundary = _Boundary(
        position=position,
        normal=surface_normal(*surface),
        element_area=surface_element_area(*surface),
        target_normal_field=(
            None
            if target_normal_field is None
            else as_scalar_set(target_normal_field, position.shape[0], "target_normal_field")
        ),
        centre_line=jnp.sum(coefficients[:1], axis=0),
        minor_radius=minor_radius,
        growth=cross_sections / minor_radius,
    )
    plasma_surface_area = 2.0 * field_period_count * jnp.sum(boundary.element_area)
    grid = _Grid(field_period_count, point_count, side_point_count)
    models: dict[str, ModelFunction] = {
        "squared_flux": partial(_squared_flux, grid=grid, boundary=boundary),
        "relative_squared_flux": partial(_relative_squared_flux, grid=grid, boundary=boundary),
        "coil_set_length": partial(_coil_set_length, grid=grid),
        "speed_variance": partial(_speed_variance, grid=grid),
        "peak_force_per_length": partial(_peak_force_per_length, grid=grid),
        "peak_winding_pack_stress": peak_winding_pack_stress,
        "peak_coil_field": partial(_peak_coil_field, grid=grid),
        "stored_magnetic_energy": partial(_stored_magnetic_energy, grid=grid),
        "peak_tape_strain": partial(_peak_tape_strain, grid=grid),
        "coil_coil_distance": partial(_coil_coil_distance, grid=grid),
        "coil_plasma_distance": partial(_coil_plasma_distance, grid=grid, boundary=boundary),
        "coil_coil_clearance": partial(_coil_coil_clearance, grid=grid),
        "coil_plasma_clearance": partial(_coil_plasma_clearance, grid=grid, boundary=boundary),
        "bend_radius": partial(_bend_radius, grid=grid),
        "turn_bend_radius": partial(_turn_bend_radius, grid=grid),
        "closed_line_residue": partial(_closed_line_residue, grid=grid, boundary=boundary),
        "magnetic_field_strength": partial(_magnetic_field_strength, grid=grid, boundary=boundary),
        "coil_current": _largest_current,
        "coil_count": partial(_coil_count, grid=grid),
        "coil_set_inductance": _inductance_of_energy,
        "major_radius": lambda: major_radius,
        "minor_radius": lambda: minor_radius,
        "plasma_surface_area": lambda: plasma_surface_area,
        "coil_major_radius": partial(_coil_major_radius, grid=grid),
        "coil_minor_radius": partial(_coil_minor_radius, grid=grid),
        "coil_plasma_distance_slope": partial(
            _coil_plasma_distance_slope, grid=grid, boundary=boundary
        ),
    }
    return assemble({**models, **(extra_models or {})})


def _whole_coil_set(
    coil_set_coefficients: ArrayLike, coil_currents: ArrayLike, field_period_count: int
) -> tuple[Array, Array, int]:
    """Every coil of a stellarator and its current, from those of half a field period.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    coil_currents : ArrayLike
        Current in each of those coils, in A, of shape ``(C,)``.
    field_period_count : int
        Number of field periods.

    Returns
    -------
    tuple[Array, Array, int]
        The coefficients of every coil, in m and of shape ``(2 Np C, M, 3)``, their
        currents, in A and of shape ``(2 Np C,)``, and the number of coils given that
        are among them, which are the first: ``C``, or none without a field period.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``, or
        ``coil_currents`` does not have shape ``(C,)`` for the same ``C``.
    """
    coefficients, currents = _coil_set(coil_set_coefficients, coil_currents)
    whole_coefficients, first_coil_count = _whole_centre_lines(coefficients, field_period_count)
    return (
        whole_coefficients,
        symmetric_coil_currents(currents, field_period_count),
        first_coil_count,
    )


def _whole_centre_lines(
    coil_set_coefficients: ArrayLike, field_period_count: int
) -> tuple[Array, int]:
    """Centre line of every coil of a stellarator, from those of half a field period.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    field_period_count : int
        Number of field periods.

    Returns
    -------
    tuple[Array, int]
        The coefficients of every coil, in m and of shape ``(2 Np C, M, 3)``, and the
        number of coils given that are among them, which are the first: ``C``, or none
        without a field period.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``.
    """
    coefficients = as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    whole_coefficients = symmetric_coil_set(coefficients, field_period_count)
    return whole_coefficients, min(coefficients.shape[0], whole_coefficients.shape[0])


def _rotation_of_each_coil(
    winding_pack_rotation: ArrayLike, coil_count: int, grid: _Grid, *, with_images: bool = False
) -> Array:
    """Rotation of the winding pack at each point of each coil, or of every coil of the torus.

    Parameters
    ----------
    winding_pack_rotation : ArrayLike
        Angle of each winding pack from the centroid frame of its coil, in rad, a
        scalar or of shape ``(C, N)``.
    coil_count : int
        Number ``C`` of coils of half a field period.
    grid : _Grid
        The number ``N`` of points on each coil.
    with_images : bool
        Whether to give the rotation of the ``2 Np`` images of each coil as well, in
        the order of `symmetric_coil_set`. An image has the rotation of its coil at
        each curve parameter: it is its coil turned as a rigid body, and the centroid
        frame turns with it.

    Returns
    -------
    Array
        The rotation, in rad, of shape ``(C, N)``, or ``(2 Np C, N)`` with the images.

    Raises
    ------
    ValueError
        If ``winding_pack_rotation`` does not broadcast to the shape ``(C, N)``.
    """
    rotation = as_scalar_grid(
        winding_pack_rotation, (coil_count, max(grid.point_count, 0)), "winding_pack_rotation"
    )
    image_count = 2 * max(grid.field_period_count, 0) if with_images else 1
    return jnp.tile(rotation, (image_count, 1))


def _boundary_field(
    coil_set_coefficients: ArrayLike, coil_currents: ArrayLike, grid: _Grid, boundary: _Boundary
) -> Array:
    """Magnetic field of every coil of a stellarator at the points of its boundary.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    coil_currents : ArrayLike
        Current in each of those coils, in A, of shape ``(C,)``.
    grid : _Grid
        The numbers of field periods and of points.
    boundary : _Boundary
        The points of the boundary in half a field period.

    Returns
    -------
    Array
        The field at each point, in T, of shape ``(P, 3)``.

    Raises
    ------
    ValueError
        If ``coil_set_coefficients`` does not have shape ``(C, M, 3)``, or
        ``coil_currents`` does not have shape ``(C,)`` for the same ``C``.
    """
    coefficients, currents, _ = _whole_coil_set(
        coil_set_coefficients, coil_currents, grid.field_period_count
    )
    return curve_set_magnetic_field(coefficients, grid.point_count, currents, boundary.position)


def _squared_flux(
    coil_set_coefficients: ArrayLike, coil_currents: ArrayLike, *, grid: _Grid, boundary: _Boundary
) -> Array:
    """Squared flux of the field of the coils through the whole boundary.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    coil_currents : ArrayLike
        Current in each of those coils, in A, of shape ``(C,)``.
    grid : _Grid
        The numbers of field periods and of points.
    boundary : _Boundary
        The points of the boundary in half a field period, with the target.

    Returns
    -------
    Array
        ``2 Np`` times `squared_flux` over those points, in T^2 m^2, a scalar.
    """
    field = _boundary_field(coil_set_coefficients, coil_currents, grid, boundary)
    half_period_flux = squared_flux(
        field, boundary.normal, boundary.element_area, boundary.target_normal_field
    )
    return 2.0 * grid.field_period_count * half_period_flux


def _relative_squared_flux(
    coil_set_coefficients: ArrayLike, coil_currents: ArrayLike, *, grid: _Grid, boundary: _Boundary
) -> Array:
    """Relative squared flux of the field of the coils through the whole boundary.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    coil_currents : ArrayLike
        Current in each of those coils, in A, of shape ``(C,)``.
    grid : _Grid
        The numbers of field periods and of points.
    boundary : _Boundary
        The points of the boundary in half a field period.

    Returns
    -------
    Array
        ``2 Np`` times `relative_squared_flux` over those points, in m^2, a scalar.
    """
    field = _boundary_field(coil_set_coefficients, coil_currents, grid, boundary)
    half_period_flux = relative_squared_flux(field, boundary.normal, boundary.element_area)
    return 2.0 * grid.field_period_count * half_period_flux


def _coil_set_length(coil_set_coefficients: ArrayLike, *, grid: _Grid) -> Array:
    """Sum of the lengths of the coils of half a field period.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of their centre lines, in m, of shape ``(C, M, 3)``.
    grid : _Grid
        The number of points on each coil.

    Returns
    -------
    Array
        The sum of `curve_length` over the coils, in m, a scalar.
    """
    length: Array = jax.vmap(lambda curve: curve_length(curve, grid.point_count))(
        as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    )
    return jnp.sum(length)


def _speed_variance(coil_set_coefficients: ArrayLike, *, grid: _Grid) -> Array:
    """Mean over the coils of half a field period of the variance of their speed.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of their centre lines, in m, of shape ``(C, M, 3)``.
    grid : _Grid
        The number of points on each coil.

    Returns
    -------
    Array
        The mean of `curve_speed_variance` over the coils, dimensionless, a scalar. No
        coils give ``nan``.
    """
    variance: Array = jax.vmap(lambda curve: curve_speed_variance(curve, grid.point_count))(
        as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    )
    return jnp.mean(variance)


def _peak_force_per_length(
    coil_set_coefficients: ArrayLike,
    coil_currents: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    smoothing_force_per_length: ArrayLike,
    *,
    grid: _Grid,
) -> Array:
    """Largest force per length on the coils of half a field period, smoothed.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    coil_currents : ArrayLike
        Current in each of those coils, in A, of shape ``(C,)``.
    winding_pack_width : ArrayLike
        Length of one side of every cross-section, in m, a scalar.
    winding_pack_ratio : ArrayLike
        The width over the length of the other side, dimensionless, a scalar.
    smoothing_force_per_length : ArrayLike
        Scale of the smooth maximum, in N/m, a scalar.
    grid : _Grid
        The numbers of field periods and of points.

    Returns
    -------
    Array
        The smooth maximum, over the points of those coils, of the magnitude of the
        force per length in the field of every coil of the stellarator, in N/m, a
        scalar.
    """
    coefficients, currents, coil_count = _whole_coil_set(
        coil_set_coefficients, coil_currents, grid.field_period_count
    )
    force_per_length = _first_coils_force_per_length(
        coefficients,
        grid.point_count,
        currents,
        _regularization_length(winding_pack_width, winding_pack_ratio),
        coil_count,
    )
    return smooth_maximum(_norm(force_per_length), smoothing_force_per_length)


def _peak_coil_field(
    coil_set_coefficients: ArrayLike,
    coil_currents: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    winding_pack_rotation: ArrayLike,
    smoothing_field_strength: ArrayLike,
    *,
    grid: _Grid,
) -> Array:
    """Largest field strength on the conductors of the coils of half a field period, smoothed.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    coil_currents : ArrayLike
        Current in each of those coils, in A, of shape ``(C,)``.
    winding_pack_width : ArrayLike
        Length of the side of every cross-section along its normal, in m, a scalar.
    winding_pack_ratio : ArrayLike
        The width over the length of the other side, dimensionless, a scalar.
    winding_pack_rotation : ArrayLike
        Angle of each winding pack from the centroid frame of its coil, in rad, a
        scalar or of shape ``(C, N)``.
    smoothing_field_strength : ArrayLike
        Scale of the smooth maximum, in T, a scalar.
    grid : _Grid
        The numbers of field periods, of points and of places on a side.

    Returns
    -------
    Array
        The smooth maximum, over every sampled place of the surface of those
        conductors, of the strength of the field of every coil of the stellarator, in
        T, a scalar.
    """
    coefficients, currents, first_coil_count = _whole_coil_set(
        coil_set_coefficients, coil_currents, grid.field_period_count
    )
    coil_count = as_vector_sets(coil_set_coefficients, "coil_set_coefficients").shape[0]
    rotation = _rotation_of_each_coil(winding_pack_rotation, coil_count, grid)
    winding_pack = (
        jnp.asarray(winding_pack_width, dtype=jnp.float64),
        jnp.asarray(winding_pack_ratio, dtype=jnp.float64),
        rotation[:first_coil_count],
    )
    field_strength = _first_coils_field_strength(
        coefficients, grid.point_count, currents, winding_pack, grid.side_point_count
    )
    return smooth_maximum(field_strength, smoothing_field_strength)


def _stored_magnetic_energy(
    coil_set_coefficients: ArrayLike,
    coil_currents: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    *,
    grid: _Grid,
) -> Array:
    """Magnetic energy stored in every coil of a stellarator.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    coil_currents : ArrayLike
        Current in each of those coils, in A, of shape ``(C,)``.
    winding_pack_width : ArrayLike
        Length of one side of every cross-section, in m, a scalar.
    winding_pack_ratio : ArrayLike
        The width over the length of the other side, dimensionless, a scalar.
    grid : _Grid
        The numbers of field periods and of points.

    Returns
    -------
    Array
        `coil_set_magnetic_energy` of all the coils, in J, a scalar.
    """
    coefficients, currents, _ = _whole_coil_set(
        coil_set_coefficients, coil_currents, grid.field_period_count
    )
    inductance_matrix = winding_pack_inductance_matrix(
        coefficients, grid.point_count, winding_pack_width, winding_pack_ratio
    )
    return coil_set_magnetic_energy(inductance_matrix, currents)


def _peak_tape_strain(
    coil_set_coefficients: ArrayLike,
    winding_pack_rotation: ArrayLike,
    tape_width: ArrayLike,
    smoothing_strain: ArrayLike,
    *,
    grid: _Grid,
) -> Array:
    """Largest strain of the tape of the coils of half a field period, smoothed.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of their centre lines, in m, of shape ``(C, M, 3)``.
    winding_pack_rotation : ArrayLike
        Angle of each winding pack from the centroid frame of its coil, in rad, a
        scalar or of shape ``(C, N)``.
    tape_width : ArrayLike
        Width of the tape, in m, a scalar.
    smoothing_strain : ArrayLike
        Scale of the smooth maximum, dimensionless, a scalar.
    grid : _Grid
        The number of points on each coil.

    Returns
    -------
    Array
        The smooth maximum of `tape_strain` over the points of the coils,
        dimensionless, a scalar.
    """
    coefficients = as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    rotation = _rotation_of_each_coil(winding_pack_rotation, coefficients.shape[0], grid)
    strain: Array = jax.vmap(
        lambda curve, coil_rotation: tape_strain(curve, grid.point_count, coil_rotation, tape_width)
    )(coefficients, rotation)
    return smooth_maximum(strain, smoothing_strain)


def _coil_coil_distance(
    coil_set_coefficients: ArrayLike, smoothing_length: ArrayLike, *, grid: _Grid
) -> Array:
    """Smallest distance from a centre line of half a field period to another, smoothed.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.
    grid : _Grid
        The numbers of field periods and of points.

    Returns
    -------
    Array
        The smooth minimum of the distances of `curve_set_coil_distance` from each of
        those coils to every other coil of the stellarator, in m, a scalar.
    """
    coefficients, first_coil_count = _whole_centre_lines(
        coil_set_coefficients, grid.field_period_count
    )
    return _first_coils_distance(coefficients, grid.point_count, smoothing_length, first_coil_count)


def _coil_plasma_distance(
    coil_set_coefficients: ArrayLike,
    smoothing_length: ArrayLike,
    *,
    grid: _Grid,
    boundary: _Boundary,
) -> Array:
    """Smallest distance from the plasma to a centre line of a stellarator, smoothed.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.
    grid : _Grid
        The numbers of field periods and of points.
    boundary : _Boundary
        The points of the boundary in half a field period.

    Returns
    -------
    Array
        `curve_set_plasma_distance` from those points to every coil of the
        stellarator, in m, a scalar.
    """
    return curve_set_plasma_distance(
        symmetric_coil_set(coil_set_coefficients, grid.field_period_count),
        grid.point_count,
        boundary.position,
        smoothing_length,
    )


def _coil_coil_clearance(
    coil_set_coefficients: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    winding_pack_rotation: ArrayLike,
    smoothing_length: ArrayLike,
    *,
    grid: _Grid,
) -> Array:
    """Smallest gap from a winding pack of half a field period to another, smoothed.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    winding_pack_width : ArrayLike
        Length of the side of every cross-section along its normal, in m, a scalar.
    winding_pack_ratio : ArrayLike
        The width over the length of the other side, dimensionless, a scalar.
    winding_pack_rotation : ArrayLike
        Angle of each winding pack from the centroid frame of its coil, in rad, a
        scalar or of shape ``(C, N)``.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.
    grid : _Grid
        The numbers of field periods, of points and of places on a side.

    Returns
    -------
    Array
        The smooth minimum of the gaps of `winding_pack_set_coil_clearance` from each
        of those winding packs to every other one of the stellarator, in m, a scalar.
    """
    coil_count = as_vector_sets(coil_set_coefficients, "coil_set_coefficients").shape[0]
    coefficients, first_coil_count = _whole_centre_lines(
        coil_set_coefficients, grid.field_period_count
    )
    winding_pack = (
        jnp.asarray(winding_pack_width, dtype=jnp.float64),
        jnp.asarray(winding_pack_ratio, dtype=jnp.float64),
        _rotation_of_each_coil(winding_pack_rotation, coil_count, grid, with_images=True),
    )
    return _first_coils_clearance(
        coefficients,
        grid.point_count,
        winding_pack,
        grid.side_point_count,
        smoothing_length,
        first_coil_count,
    )


def _coil_plasma_clearance(
    coil_set_coefficients: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    winding_pack_rotation: ArrayLike,
    smoothing_length: ArrayLike,
    *,
    grid: _Grid,
    boundary: _Boundary,
) -> Array:
    """Smallest gap from the plasma to a winding pack of a stellarator, smoothed.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    winding_pack_width : ArrayLike
        Length of the side of every cross-section along its normal, in m, a scalar.
    winding_pack_ratio : ArrayLike
        The width over the length of the other side, dimensionless, a scalar.
    winding_pack_rotation : ArrayLike
        Angle of each winding pack from the centroid frame of its coil, in rad, a
        scalar or of shape ``(C, N)``.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.
    grid : _Grid
        The numbers of field periods and of points.
    boundary : _Boundary
        The points of the boundary in half a field period.

    Returns
    -------
    Array
        `winding_pack_set_plasma_clearance` from those points to every winding pack of
        the stellarator, in m, a scalar.
    """
    coefficients = as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    return winding_pack_set_plasma_clearance(
        symmetric_coil_set(coefficients, grid.field_period_count),
        grid.point_count,
        winding_pack_width,
        winding_pack_ratio,
        _rotation_of_each_coil(
            winding_pack_rotation, coefficients.shape[0], grid, with_images=True
        ),
        boundary.position,
        smoothing_length,
    )


def _bend_radius(
    coil_set_coefficients: ArrayLike, smoothing_length: ArrayLike, *, grid: _Grid
) -> Array:
    """Smallest radius of curvature of the centre lines of half a field period, smoothed.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines, in m, of shape ``(C, M, 3)``.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.
    grid : _Grid
        The number of points on each coil.

    Returns
    -------
    Array
        The smooth minimum of `curve_bend_radius` over the coils, which is that of the
        radii at all their points, in m, a scalar.
    """
    radius: Array = jax.vmap(
        lambda curve: curve_bend_radius(curve, grid.point_count, smoothing_length)
    )(as_vector_sets(coil_set_coefficients, "coil_set_coefficients"))
    return smooth_minimum(radius, smoothing_length)


def _turn_bend_radius(
    coil_set_coefficients: ArrayLike,
    winding_pack_width: ArrayLike,
    winding_pack_ratio: ArrayLike,
    winding_pack_rotation: ArrayLike,
    smoothing_length: ArrayLike,
    *,
    grid: _Grid,
) -> Array:
    """Smallest radius of curvature of the turns at the corners of the winding packs, smoothed.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    winding_pack_width : ArrayLike
        Length of the side of every cross-section along its normal, in m, a scalar.
    winding_pack_ratio : ArrayLike
        The width over the length of the other side, dimensionless, a scalar.
    winding_pack_rotation : ArrayLike
        Angle of each winding pack from the centroid frame of its coil, in rad, a
        scalar or of shape ``(C, N)``.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.
    grid : _Grid
        The number of points on each coil.

    Returns
    -------
    Array
        The smooth minimum of `winding_pack_bend_radius` over the coils, which is that
        of the radii of all their corner turns, in m, a scalar.
    """
    coefficients = as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    rotation = _rotation_of_each_coil(winding_pack_rotation, coefficients.shape[0], grid)
    radius: Array = jax.vmap(
        lambda curve, coil_rotation: winding_pack_bend_radius(
            curve,
            grid.point_count,
            winding_pack_width,
            winding_pack_ratio,
            coil_rotation,
            smoothing_length,
        )
    )(coefficients, rotation)
    return smooth_minimum(radius, smoothing_length)


def _axis_near_the_boundary(
    coefficients: Array, currents: Array, grid: _Grid, boundary: _Boundary
) -> tuple[Array, Array, Array]:
    """Call the compiled `magnetic_axis` with the centre line and the minor radius of a boundary.

    Parameters
    ----------
    coefficients : Array
        Fourier coefficients of the centre lines of every coil, in m, of shape
        ``(2 Np C, M, 3)``.
    currents : Array
        Current in each of those coils, in A, of shape ``(2 Np C,)``.
    grid : _Grid
        The numbers of field periods and of points.
    boundary : _Boundary
        The centre line and the minor radius of the boundary.

    Returns
    -------
    tuple[Array, Array, Array]
        The points of the axis and the piece of it that each stands for, in m, and the
        residue of the closed line, dimensionless, as `magnetic_axis` gives them.
    """
    axis: tuple[Array, Array, Array] = _compiled_magnetic_axis(
        coefficients,
        grid.point_count,
        currents,
        grid.field_period_count,
        boundary.centre_line,
        boundary.minor_radius,
    )
    return axis


def _closed_line_residue(
    coil_set_coefficients: ArrayLike, coil_currents: ArrayLike, *, grid: _Grid, boundary: _Boundary
) -> Array:
    """Residue of the closed line of the field of the coils near the centre of the plasma.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    coil_currents : ArrayLike
        Current in each of those coils, in A, of shape ``(C,)``.
    grid : _Grid
        The numbers of field periods and of points.
    boundary : _Boundary
        The centre line and the minor radius of the boundary, near which the line is.

    Returns
    -------
    Array
        The residue that `magnetic_axis` gives, dimensionless, a scalar.
    """
    coefficients, currents, _ = _whole_coil_set(
        coil_set_coefficients, coil_currents, grid.field_period_count
    )
    _, _, residue = _axis_near_the_boundary(coefficients, currents, grid, boundary)
    return residue


def _magnetic_field_strength(
    coil_set_coefficients: ArrayLike, coil_currents: ArrayLike, *, grid: _Grid, boundary: _Boundary
) -> Array:
    """Mean strength of the field of the coils along their magnetic axis.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    coil_currents : ArrayLike
        Current in each of those coils, in A, of shape ``(C,)``.
    grid : _Grid
        The numbers of field periods and of points.
    boundary : _Boundary
        The centre line and the minor radius of the boundary, near which the axis is.

    Returns
    -------
    Array
        The mean over the length of the axis, in T, a scalar, and ``nan`` without an axis.
    """
    coefficients, currents, _ = _whole_coil_set(
        coil_set_coefficients, coil_currents, grid.field_period_count
    )
    position, line_element, _ = _axis_near_the_boundary(coefficients, currents, grid, boundary)

    def _mean_field_strength(
        centre_lines: Array, each_current: Array, axis_position: Array, axis_element: Array
    ) -> Array:
        """Mean over the length of a line of the strength of the field of the coils on it."""
        field = curve_set_magnetic_field(
            centre_lines, grid.point_count, each_current, axis_position
        )
        element_length = _norm(axis_element)
        return jnp.sum(_norm(field) * element_length) / jnp.sum(element_length)

    # Without an axis the strength is nan and passes no derivative on: a product with a
    # position that is nan would have a derivative that is.
    return guarded(
        _mean_field_strength,
        jnp.all(jnp.isfinite(position)) & jnp.all(jnp.isfinite(line_element)),
        coefficients,
        currents,
        position,
        line_element,
        hold=True,
    )


def _largest_current(coil_currents: ArrayLike) -> Array:
    """Compute the largest magnitude of the current in a coil.

    Parameters
    ----------
    coil_currents : ArrayLike
        Current in each coil of half a field period, in A, of shape ``(C,)``.

    Returns
    -------
    Array
        The largest magnitude, in A, a scalar, and zero without coils.
    """
    return jnp.max(jnp.abs(jnp.asarray(coil_currents, dtype=jnp.float64)), initial=0.0)


def _coil_count(coil_set_coefficients: ArrayLike, *, grid: _Grid) -> Array:
    """Count the coils of a stellarator.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    grid : _Grid
        The number of field periods.

    Returns
    -------
    Array
        The number of all the coils, dimensionless, a scalar.
    """
    coefficients, _ = _whole_centre_lines(coil_set_coefficients, grid.field_period_count)
    return jnp.asarray(coefficients.shape[0], dtype=jnp.float64)


def _inductance_of_energy(stored_magnetic_energy: ArrayLike, coil_current: ArrayLike) -> Array:
    """Inductance of a coil set that stores an energy at a current.

    Parameters
    ----------
    stored_magnetic_energy : ArrayLike
        Magnetic energy stored in the coils, in J, a scalar.
    coil_current : ArrayLike
        Largest current in a coil, in A, a scalar.

    Returns
    -------
    Array
        Twice the energy over the square of the current, in H, a scalar.
    """
    current = jnp.asarray(coil_current, dtype=jnp.float64)
    # An energy that is infinite, as that of two coils on one centre line, gives an
    # inductance that is, whose derivative with respect to the current is too.
    return guarded(
        lambda energy, largest_current: 2.0 * energy / largest_current**2,
        jnp.isfinite(jnp.asarray(stored_magnetic_energy, dtype=jnp.float64))
        & none_is_nan(current)
        & (current != 0.0),
        stored_magnetic_energy,
        current,
        hold=True,
    )


def _centroids(coil_set_coefficients: ArrayLike, grid: _Grid) -> tuple[Array, Array]:
    """Centroid of each coil of half a field period, and the mean distance of the coil from it.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of their centre lines, in m, of shape ``(C, M, 3)``.
    grid : _Grid
        The number of points on each coil.

    Returns
    -------
    tuple[Array, Array]
        The centroids, in m, of shape ``(C, 3)``, and the mean distances, in m, of shape
        ``(C,)``, both with the length along the coil as the weight.
    """

    def centroid_of(curve: Array) -> tuple[Array, Array]:
        """Centroid of one coil and its mean distance from it.

        Parameters
        ----------
        curve : Array
            Fourier coefficients of the coil, in m, of shape ``(M, 3)``.

        Returns
        -------
        tuple[Array, Array]
            The centroid, in m, of shape ``(3,)``, and the mean distance, in m, a scalar.
        """
        position = _curve_derivative(curve, grid.point_count, 0)
        speed = _norm(_curve_derivative(curve, grid.point_count, 1))
        # Dividing after the sums gives `nan`, and not zero, for a coil without points.
        centroid = speed @ position / jnp.sum(speed)
        return centroid, speed @ _norm(position - centroid) / jnp.sum(speed)

    centroids: tuple[Array, Array] = jax.vmap(centroid_of)(
        as_vector_sets(coil_set_coefficients, "coil_set_coefficients")
    )
    return centroids


def _coil_major_radius(coil_set_coefficients: ArrayLike, *, grid: _Grid) -> Array:
    """Mean distance of the centroids of the coils from the ``z`` axis.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    grid : _Grid
        The number of points on each coil.

    Returns
    -------
    Array
        The mean over the coils, in m, a scalar, and ``nan`` without coils.
    """
    centroid, _ = _centroids(coil_set_coefficients, grid)
    return jnp.mean(_norm(centroid[:, :2]))


def _coil_minor_radius(coil_set_coefficients: ArrayLike, *, grid: _Grid) -> Array:
    """Mean distance of the coils from their centroids.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    grid : _Grid
        The number of points on each coil.

    Returns
    -------
    Array
        The mean over the coils of the mean distance of each, in m, a scalar, and ``nan``
        without coils.
    """
    _, mean_distance = _centroids(coil_set_coefficients, grid)
    return jnp.mean(mean_distance)


def _coil_plasma_distance_slope(
    coil_set_coefficients: ArrayLike,
    smoothing_length: ArrayLike,
    *,
    grid: _Grid,
    boundary: _Boundary,
) -> Array:
    """Change of the smallest distance from the plasma to a coil with the minor radius.

    Parameters
    ----------
    coil_set_coefficients : ArrayLike
        Fourier coefficients of the centre lines of the coils of half a field period,
        in m, of shape ``(C, M, 3)``.
    smoothing_length : ArrayLike
        Length of the smooth minimum, in m, a scalar.
    grid : _Grid
        The numbers of field periods and of points.
    boundary : _Boundary
        The points of the boundary in half a field period, and how they move as the
        minor radius grows.

    Returns
    -------
    Array
        The derivative of `curve_set_plasma_distance` with respect to the minor radius,
        dimensionless, a scalar.
    """
    coefficients = symmetric_coil_set(coil_set_coefficients, grid.field_period_count)
    slope: Array
    _, slope = jax.jvp(
        lambda position: curve_set_plasma_distance(
            coefficients, grid.point_count, position, smoothing_length
        ),
        (boundary.position,),
        (boundary.growth,),
    )
    return slope
