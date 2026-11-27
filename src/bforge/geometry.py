"""Geometry of a toroidal plasma and of the wall around it."""

import jax.numpy as jnp
from jax import Array
from numpy.typing import ArrayLike


def torus_volume(major_radius: ArrayLike, minor_radius: ArrayLike) -> Array:
    r"""Volume of a torus with a circular cross-section.

    Parameters
    ----------
    major_radius : ArrayLike
        Major radius of the torus, in m.
    minor_radius : ArrayLike
        Minor radius of the torus, in m. For a stellarator, the average minor radius of
        the plasma.

    Returns
    -------
    Array
        The volume, in m^3, with the broadcast shape of the arguments. A negative major
        radius gives a negative volume. A minor radius larger than the major radius
        gives a number that is not the volume of a solid, because the disc then
        crosses the axis.

    Notes
    -----
    A disc of area :math:`\pi a^2` whose centre travels around a circle of length
    :math:`2 \pi R` sweeps the volume

    .. math::

        V = 2 \pi^2 R\, a^2

    (Pappus's centroid theorem). The plasma of a stellarator is not a circular torus;
    its average minor radius is the :math:`a` for which this expression gives its
    volume. The volume of a given configuration scales as :math:`R a^2` with its size
    [1]_.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (5).

    Examples
    --------
    >>> import bforge
    >>> float(bforge.torus_volume(12.74, 1.3))
    424.997
    """
    plasma_major_radius = jnp.asarray(major_radius, dtype=jnp.float64)
    plasma_minor_radius = jnp.asarray(minor_radius, dtype=jnp.float64)
    return 2.0 * jnp.pi**2 * plasma_major_radius * plasma_minor_radius * plasma_minor_radius


def plasma_surface_area(
    major_radius: ArrayLike,
    minor_radius: ArrayLike,
    reference_major_radius: ArrayLike,
    reference_minor_radius: ArrayLike,
    reference_plasma_surface_area: ArrayLike,
) -> Array:
    r"""Surface area of a stellarator plasma, scaled from a reference size.

    Parameters
    ----------
    major_radius : ArrayLike
        Major radius of the plasma, in m.
    minor_radius : ArrayLike
        Average minor radius of the plasma, in m.
    reference_major_radius : ArrayLike
        Major radius at which the reference area was computed, in m. Zero gives
        ``inf`` or ``nan``.
    reference_minor_radius : ArrayLike
        Average minor radius at which the reference area was computed, in m. Zero
        gives ``inf`` or ``nan``.
    reference_plasma_surface_area : ArrayLike
        Area of the last closed flux surface of the configuration at the reference
        size, in m^2.

    Returns
    -------
    Array
        The area of the last closed flux surface, in m^2, with the broadcast shape of
        the arguments. A negative radius gives a negative area.

    Notes
    -----
    The surface of a stellarator plasma is larger than that of the circular torus
    with the same radii, :math:`4 \pi^2 R a`, by a factor that belongs to the
    configuration. The area :math:`\hat S` is therefore computed once from the shape
    of the plasma, at the radii :math:`\hat R` and :math:`\hat a`, and scaled as the
    area of a torus is [1]_:

    .. math::

        S = \hat S\, \frac{R}{\hat R}\, \frac{a}{\hat a}.

    References
    ----------
    .. [1] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (5).

    Examples
    --------
    A plasma with 1960 m^2 at a major radius of 22 m, built at half the size:

    >>> import bforge
    >>> float(bforge.plasma_surface_area(11.0, 0.9, 22.0, 1.8, 1960.0))
    490.0
    """
    major_radius_ratio = jnp.asarray(major_radius, dtype=jnp.float64) / jnp.asarray(
        reference_major_radius, dtype=jnp.float64
    )
    minor_radius_ratio = jnp.asarray(minor_radius, dtype=jnp.float64) / jnp.asarray(
        reference_minor_radius, dtype=jnp.float64
    )
    return (
        jnp.asarray(reference_plasma_surface_area, dtype=jnp.float64)
        * major_radius_ratio
        * minor_radius_ratio
    )


def first_wall_area(
    plasma_surface_area: ArrayLike, minor_radius: ArrayLike, scrape_off_thickness: ArrayLike
) -> Array:
    r"""Area of a first wall that follows the plasma surface at a distance.

    Parameters
    ----------
    plasma_surface_area : ArrayLike
        Area of the last closed flux surface, in m^2.
    minor_radius : ArrayLike
        Average minor radius of the plasma, in m. Zero gives ``inf`` or ``nan``.
    scrape_off_thickness : ArrayLike
        Average distance between the last closed flux surface and the first wall, in
        m.

    Returns
    -------
    Array
        The area of the first wall, in m^2, with the broadcast shape of the arguments.
        Openings for ports and divertors are not subtracted. A thickness below minus
        the minor radius gives a negative area.

    Notes
    -----
    The area of a torus is proportional to its minor radius, so a wall at the average
    minor radius :math:`a + \Delta` has the area [1]_

    .. math::

        A = S\, \frac{a + \Delta}{a}.

    References
    ----------
    .. [1] UKAEA, PROCESS systems code, documentation of the stellarator model,
       "Machine build", and ``st_build`` in ``process/models/stellarator/build.py``,
       https://github.com/ukaea/PROCESS. It follows from the scaling of [2]_ with the
       minor radius.
    .. [2] J. Lion et al., "A general stellarator version of the systems code
       PROCESS", Nucl. Fusion 61, 126021 (2021), DOI 10.1088/1741-4326/ac2dbf,
       Eq. (5).

    Examples
    --------
    A wall 0.3 m outside a plasma of 1960 m^2 and 1.8 m minor radius:

    >>> import bforge
    >>> float(bforge.first_wall_area(1960.0, 1.8, 0.3))
    2286.67
    """
    plasma_minor_radius = jnp.asarray(minor_radius, dtype=jnp.float64)
    wall_minor_radius = plasma_minor_radius + jnp.asarray(scrape_off_thickness, dtype=jnp.float64)
    return (
        jnp.asarray(plasma_surface_area, dtype=jnp.float64)
        * wall_minor_radius
        / plasma_minor_radius
    )
