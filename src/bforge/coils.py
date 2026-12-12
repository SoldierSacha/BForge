"""The models of the coils of a stellarator, assembled into one."""

from collections.abc import Mapping
from dataclasses import dataclass
from functools import partial

import jax
import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._smooth import smooth_maximum, smooth_minimum
from bforge._validation import as_scalar_set, as_vector_sets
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
from bforge.curve import _norm, curve_length, curve_speed_variance
from bforge.flux import relative_squared_flux, squared_flux
from bforge.inductance import coil_set_magnetic_energy, winding_pack_inductance_matrix
from bforge.magnets import peak_winding_pack_stress
from bforge.surface import surface_element_area, surface_normal, surface_position
from bforge.symmetry import symmetric_coil_currents, symmetric_coil_set
from bforge.tape import tape_strain
from bforge.winding_pack import _regularization_length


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
      `curve_bend_radius` and of `winding_pack_bend_radius` over the coils given.

    Parameters
    ----------
    field_period_count : int
        Number :math:`N_p` of field periods of the stellarator. Zero leaves no coil
        and gives ``nan`` for the two squared fluxes, and a negative value has no
        meaning.
    point_count : int
        Number ``N`` of points of `curve_position` on each coil, at which the
        quantities along a coil are taken and over which every integral along a coil
        is summed. A value below 1 leaves no point on a coil: the squared flux is then
        that of no field, and every other quantity is ``nan`` or infinite.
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
        SI units. No coils give no field: a squared flux of zero without a target,
        and ``nan`` for the relative squared flux and for the variance of the speed.
        A quantity is ``nan`` or ``inf`` where a function that it is taken from is,
        and the derivative of a largest force is ``nan`` where the force on a point of
        a coil is zero.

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
    function of the sampled values :math:`g_k` with the scale :math:`s`, Eqs. (3) and
    (4) of [3]_ with :math:`1 / s` for its multiplier,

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
    functions it joins and has it recover circular coils from their own field.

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
       Eqs. (3), (4) and (6), https://ntrs.nasa.gov/citations/19890007408.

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
    boundary = _Boundary(
        position=position,
        normal=surface_normal(*surface),
        element_area=surface_element_area(*surface),
        target_normal_field=(
            None
            if target_normal_field is None
            else as_scalar_set(target_normal_field, position.shape[0], "target_normal_field")
        ),
    )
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
    rotation = jnp.broadcast_to(
        jnp.asarray(winding_pack_rotation, dtype=jnp.float64),
        (coil_count, max(grid.point_count, 0)),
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
