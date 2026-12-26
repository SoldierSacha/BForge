"""Strain of a superconducting tape wound along the centre line of a coil."""

import jax
import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike

from bforge._guard import guarded
from bforge._validation import as_scalar_or_scalar_set, as_vectors
from bforge.curve import _curve_derivative, _norm
from bforge.winding_pack import (
    _across_rounding,
    _frame_at_points,
    _from_centroid,
    _is_finite_vector,
)


def tape_bending_strain(
    curve_coefficients: ArrayLike,
    point_count: int,
    winding_pack_rotation: ArrayLike,
    tape_width: ArrayLike,
) -> Array:
    r"""Strain at the edge of a wound tape from bending in its own plane.

    The tape is wound flat on the winding pack: its wide face is perpendicular to
    `winding_pack_normal` and its width lies along `winding_pack_binormal`, as in a
    pancake wound on a bobbin. A tape stacked the other way is one with a quarter turn
    added to ``winding_pack_rotation``.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``, in the
        row order of `curve_position`.
    point_count : int
        Number ``N`` of points, which are those of `curve_position`. A value below 1
        gives no points. It must be a Python integer and not a traced value when the
        function is compiled.
    winding_pack_rotation : ArrayLike
        Angle by which the winding pack is turned about the tangent from the
        centroid frame, in rad, a scalar or one value for each point, of shape
        ``(N,)``.
    tape_width : ArrayLike
        Width of the tape, in m, a scalar. A negative value gives a negative strain.

    Returns
    -------
    Array
        The tensile strain at the edge of the tape on the outside of the bend,
        dimensionless, of shape ``(N,)``. For a positive width it is never negative,
        and it is zero where the curvature of the centre line has no part in the plane
        of the tape. A point at which `winding_pack_normal` is ``nan`` gets ``nan``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``, or if
        ``winding_pack_rotation`` is neither a scalar nor of shape ``(N,)``.

    Notes
    -----
    A tape bent in its own plane to the radius :math:`r_C` is strained by
    :math:`x / r_C` at the distance :math:`x` from its centre line, Eq. (1) of [1]_.
    At its edge, half a width :math:`w` away, and with the curvature that lies in the
    plane of the tape,

    .. math::

        \varepsilon_\mathrm{bend} = \frac{w}{2}
            \left| \frac{d\mathbf{t}}{ds} \cdot \mathbf{q} \right|,

    where :math:`\mathbf{t}` is the tangent of the centre line, :math:`s` its arc
    length and :math:`\mathbf{q}` the binormal of the winding pack. The part of the
    curvature along the normal of the winding pack bends the tape out of its plane.
    That strain is smaller by the ratio of the thickness of the tape to its width,
    about 1 to 40, and is left out, as in [1]_.

    The strain is not differentiable where it is zero: its derivative there is
    returned as zero.

    Section 8.1 of ``docs/validation.md`` compares it with SIMSOPT.

    References
    ----------
    .. [1] C. Paz-Soldan, "Non-planar coil winding angle optimization for
       compatibility with non-insulated high-temperature superconducting magnets",
       J. Plasma Phys. 86, 815860501 (2020), DOI 10.1017/S0022377820001208,
       arXiv:2003.02154, Eq. (1).

    Examples
    --------
    A tape of 4 mm that lies in the plane of a circular coil of radius 0.5 m:

    >>> import math
    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 0.5, 0], [0.5, 0, 0]]
    >>> float(bforge.tape_bending_strain(circle, 4, 0.5 * math.pi, 0.004)[0])
    0.004
    """
    return _edge_strains(curve_coefficients, point_count, winding_pack_rotation, tape_width)[0]


def tape_torsional_strain(
    curve_coefficients: ArrayLike,
    point_count: int,
    winding_pack_rotation: ArrayLike,
    tape_width: ArrayLike,
) -> Array:
    r"""Strain at the edge of a wound tape from twisting about its centre line.

    The tape is wound flat on the winding pack, as `tape_bending_strain` describes,
    and twists as the winding pack turns about the tangent of the centre line.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``, in the
        row order of `curve_position`.
    point_count : int
        Number ``N`` of points, which are those of `curve_position`. A value below 1
        gives no points. It must be a Python integer and not a traced value when the
        function is compiled.
    winding_pack_rotation : ArrayLike
        Angle by which the winding pack is turned about the tangent from the
        centroid frame, in rad, a scalar or one value for each point, of shape
        ``(N,)``. Values for each point are the samples of a smooth periodic
        function, which ``N`` points must resolve.
    tape_width : ArrayLike
        Width of the tape, in m, a scalar. The strain is the same for a negative
        value.

    Returns
    -------
    Array
        The tensile strain at the two edges of the tape, dimensionless, of shape
        ``(N,)``. It is never negative, and zero where the winding pack does not turn
        about the tangent. A point at which `winding_pack_normal` is ``nan`` gets
        ``nan``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``, or if
        ``winding_pack_rotation`` is neither a scalar nor of shape ``(N,)``.

    Notes
    -----
    A tape of width :math:`w` twisted at the rate :math:`\omega` per length, and free
    to shorten, is strained by :math:`\tfrac{1}{2} \omega^2 (x^2 - w^2 / 12)` at the
    distance :math:`x` from its centre line, Eq. (2) of [1]_ and Eq. (5) of [2]_: a
    fibre off the centre line is a helix, and longer. At either edge, Eq. (7) of [2]_,

    .. math::

        \varepsilon_\mathrm{tor} = \frac{\omega^2 w^2}{12}, \qquad
        \omega = \frac{d\mathbf{p}}{ds} \cdot \mathbf{q},

    with :math:`\mathbf{p}` and :math:`\mathbf{q}` the normal and the binormal of the
    winding pack and :math:`s` the arc length of the centre line. The rate
    :math:`\omega` is the torsion of the centroid frame less the rate at which the
    rotation grows along the curve. For a winding pack that follows the Frenet frame
    it is the torsion of the centre line, `curve_torsion`. [2]_ obtains the strain for
    a tape twisted about its centre line by expanding the length of a fibre to first
    order in :math:`(\omega x)^2`, its Eq. (1), and by taking the net longitudinal
    force in the tape to be zero.

    A rotation given at each point is differentiated as the trigonometric polynomial
    through its ``N`` samples, which leaves out the harmonic of order ``N / 2`` of an
    even ``N`` [3]_. That is exact for a rotation that is a Fourier series of an
    order below ``N / 2``.

    Section 8.1 of ``docs/validation.md`` compares it with SIMSOPT.

    References
    ----------
    .. [1] C. Paz-Soldan, "Non-planar coil winding angle optimization for
       compatibility with non-insulated high-temperature superconducting magnets",
       J. Plasma Phys. 86, 815860501 (2020), DOI 10.1017/S0022377820001208,
       arXiv:2003.02154, Eq. (2).
    .. [2] M. Takayasu, J. V. Minervini and L. Bromberg, "Torsion strain effects on
       critical currents of HTS superconducting tapes", AIP Conf. Proc. 1219, 337
       (2010), DOI 10.1063/1.3402320, Eqs. (5) and (7).
    .. [3] S. G. Johnson, "Notes on FFT-based differentiation", MIT Applied
       Mathematics (2011), Algorithm 1, https://math.mit.edu/~stevenj/fft-deriv.pdf.

    Examples
    --------
    A tape of 4 mm on a circular coil of radius 2 m, turned by ``sin(phi)`` rad, twists
    by 0.5 rad/m at the first point:

    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 2, 0], [2, 0, 0]]
    >>> rotation = [0.0, 1.0, 0.0, -1.0]
    >>> float(bforge.tape_torsional_strain(circle, 4, rotation, 0.004)[0])
    3.33333e-07
    """
    return _edge_strains(curve_coefficients, point_count, winding_pack_rotation, tape_width)[1]


def tape_strain(
    curve_coefficients: ArrayLike,
    point_count: int,
    winding_pack_rotation: ArrayLike,
    tape_width: ArrayLike,
) -> Array:
    r"""Largest strain of a wound tape from bending in its plane and from twisting.

    The tape is wound flat on the winding pack, as `tape_bending_strain` describes.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``, in the
        row order of `curve_position`.
    point_count : int
        Number ``N`` of points, which are those of `curve_position`. A value below 1
        gives no points. It must be a Python integer and not a traced value when the
        function is compiled.
    winding_pack_rotation : ArrayLike
        Angle by which the winding pack is turned about the tangent from the
        centroid frame, in rad, a scalar or one value for each point, of shape
        ``(N,)``, as for `tape_torsional_strain`.
    tape_width : ArrayLike
        Width of the tape, in m, a scalar. A negative value has no meaning.

    Returns
    -------
    Array
        The largest tensile strain across the tape, dimensionless, of shape ``(N,)``.
        A point at which `winding_pack_normal` is ``nan`` gets ``nan``. Where the
        bending strain is zero it is not differentiable, and its part of the
        derivative is returned as zero, as in `tape_bending_strain`.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``, or if
        ``winding_pack_rotation`` is neither a scalar nor of shape ``(N,)``.

    Notes
    -----
    Both strains are largest at an edge of the tape, and at the edge on the outside
    of the bend they add, Eq. (3) of [1]_:

    .. math::

        \varepsilon_\mathrm{tot} = \varepsilon_\mathrm{bend} + \varepsilon_\mathrm{tor},

    the sum of `tape_bending_strain` and `tape_torsional_strain`. The sum takes the
    two strains to lie along the same direction, which overestimates the strain of a
    tape [1]_. Section 9.8 of ``docs/validation.md`` says by how much.

    A tape of a rare-earth barium copper oxide loses critical current, and its layers
    may come apart, above a strain of about 0.4% [1]_. A design states its limit as a
    constraint: nothing here enforces it.

    References
    ----------
    .. [1] C. Paz-Soldan, "Non-planar coil winding angle optimization for
       compatibility with non-insulated high-temperature superconducting magnets",
       J. Plasma Phys. 86, 815860501 (2020), DOI 10.1017/S0022377820001208,
       arXiv:2003.02154, Eq. (3) and Sec. II A.

    Examples
    --------
    A tape of 4 mm that lies in the plane of a circular coil of radius 0.5 m is at the
    limit of 0.4%:

    >>> import math
    >>> import bforge
    >>> circle = [[0, 0, 0], [0, 0.5, 0], [0.5, 0, 0]]
    >>> float(bforge.tape_strain(circle, 4, 0.5 * math.pi, 0.004)[0])
    0.004
    """
    bending_strain, torsional_strain = _edge_strains(
        curve_coefficients, point_count, winding_pack_rotation, tape_width
    )
    return bending_strain + torsional_strain


def _edge_strains(
    curve_coefficients: ArrayLike,
    point_count: int,
    winding_pack_rotation: ArrayLike,
    tape_width: ArrayLike,
) -> tuple[Array, Array]:
    """Strains at the edge of a wound tape from bending in its plane and from twisting.

    Parameters
    ----------
    curve_coefficients : ArrayLike
        Fourier coefficients of the centre line, in m, of shape ``(M, 3)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.
    winding_pack_rotation : ArrayLike
        Angle of the winding pack from the centroid frame, in rad, a scalar or of
        shape ``(N,)``.
    tape_width : ArrayLike
        Width of the tape, in m, a scalar.

    Returns
    -------
    tuple[Array, Array]
        The bending strain and the torsional strain, each dimensionless and of shape
        ``(N,)``.

    Raises
    ------
    ValueError
        If ``curve_coefficients`` does not have shape ``(M, 3)``, or if
        ``winding_pack_rotation`` is neither a scalar nor of shape ``(N,)``.
    """
    coefficients = as_vectors(curve_coefficients, "curve_coefficients")
    rotation, rotation_rate = _rotation_and_rate(winding_pack_rotation, point_count)
    velocity = _curve_derivative(coefficients, point_count, 1)
    across_rounding = _across_rounding(coefficients, point_count)
    # The frame at a point is a function of the vector from the centroid, of the
    # velocity and of the rotation there. Along the curve these change at the rates of
    # the velocity, of the acceleration and of the rotation.
    (_, _, binormal), (tangent_rate, normal_rate, _) = jax.jvp(
        _frame_at_points,
        (_from_centroid(coefficients, point_count), velocity, rotation, across_rounding),
        (
            velocity,
            _curve_derivative(coefficients, point_count, 2),
            rotation_rate,
            jnp.zeros_like(across_rounding),
        ),
    )
    width = jnp.asarray(tape_width, dtype=jnp.float64)

    def _strains(
        rate_of_tangent: Array, rate_of_normal: Array, along_height: Array, moving_speed: Array
    ) -> Array:
        """Bending and torsional strain at points with a frame, of shape ``(N, 2)``."""
        binormal_curvature = (
            jnp.sum(rate_of_tangent * along_height, axis=-1, keepdims=True) / moving_speed
        )
        twist_rate = jnp.sum(rate_of_normal * along_height, axis=-1, keepdims=True) / moving_speed
        # The magnitude has no derivative at zero, where zero is returned for it.
        bending_strain = guarded(
            lambda curvature: 0.5 * width * jnp.abs(curvature),
            binormal_curvature != 0.0,
            binormal_curvature,
            otherwise=0.0,
        )
        torsional_strain = twist_rate * twist_rate * width * width / 12.0
        return jnp.concatenate([bending_strain, torsional_strain], axis=-1)

    # A point without a frame gets nan: the strains are products with its binormal.
    speed = _norm(velocity)[:, None]
    edge_strains = guarded(
        _strains,
        _is_finite_vector(binormal) & (speed > 0.0),
        tangent_rate,
        normal_rate,
        binormal,
        speed,
        otherwise=jnp.nan,
    )
    return edge_strains[:, 0], edge_strains[:, 1]


def _rotation_and_rate(winding_pack_rotation: ArrayLike, point_count: int) -> tuple[Array, Array]:
    """Rotation of a winding pack at each point of a coil, and its rate along the coil.

    Parameters
    ----------
    winding_pack_rotation : ArrayLike
        Angle of the winding pack from the centroid frame, in rad, a scalar or of
        shape ``(N,)``.
    point_count : int
        Number ``N`` of points on the uniform grid of the curve parameter.

    Returns
    -------
    tuple[Array, Array]
        The rotation at each point, in rad, and its derivative with respect to the
        curve parameter, in rad per rad, each of shape ``(N,)``. The derivative of a
        rotation given at each point is that of `_periodic_derivative`.

    Raises
    ------
    ValueError
        If ``winding_pack_rotation`` is neither a scalar nor of shape ``(N,)``.
    """
    rotation = as_scalar_or_scalar_set(
        winding_pack_rotation, max(point_count, 0), "winding_pack_rotation"
    )
    if jnp.asarray(winding_pack_rotation).ndim == 0:
        return rotation, jnp.zeros(rotation.shape)
    return rotation, _periodic_derivative(rotation)


def _periodic_derivative(samples: Array) -> Array:
    """Differentiate a periodic function given on the uniform grid of its parameter.

    The derivative is that of the trigonometric polynomial through the samples, with
    the harmonic of order ``N / 2`` of an even number of samples left out: S. G.
    Johnson, "Notes on FFT-based differentiation", MIT Applied Mathematics (2011),
    Algorithm 1. It is summed harmonic by harmonic, which needs no special case for an
    empty grid.

    Parameters
    ----------
    samples : Array
        Values at the parameters ``2 pi j / N`` for ``j`` from 0 to ``N - 1``, in any
        units, of shape ``(N,)``.

    Returns
    -------
    Array
        The derivative with respect to the parameter at the same points, in the units
        of ``samples`` per rad, of shape ``(N,)``.
    """
    count = samples.shape[0]
    grid_size = max(count, 1)
    harmonic = jnp.arange(1, (count + 1) // 2)
    # The phase of each harmonic at each point is reduced in whole numbers before it
    # becomes an angle, so that a high order loses no accuracy.
    phase_count = (harmonic[None, :] * jnp.arange(count)[:, None]) % grid_size
    angle = 2.0 * jnp.pi * phase_count / grid_size
    cosine = jnp.cos(angle)
    sine = jnp.sin(angle)
    order = jnp.asarray(harmonic, dtype=jnp.float64)
    cosine_amplitude = 2.0 / grid_size * (samples @ cosine)
    sine_amplitude = 2.0 / grid_size * (samples @ sine)
    return cosine @ (order * sine_amplitude) - sine @ (order * cosine_amplitude)
