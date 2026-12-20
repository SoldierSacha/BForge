---
layout: landing
---

# Design fusion reactors with BForge

Design and optimize fusion reactors in Python, starting with stellarators, and
differentiate what you compute with JAX.

::::{grid} auto
:gutter: 2

:::{grid-item}
```{button-ref} install
:ref-type: doc
:color: primary
:class: sd-px-4

Install
```
:::

:::{grid-item}
```{button-ref} quickstart
:ref-type: doc
:color: primary
:outline:
:class: sd-px-4

Quickstart
```
:::
::::

::::{grid} 1 2 2 4
:gutter: 3

:::{grid-item-card} [Fields](reference/fields.rst)

Compute the magnetic field of your coils and trace its field lines.
:::

:::{grid-item-card} [Coils](reference/coil-geometry.rst)

Describe the shape of a coil and check that it can be built.
:::

:::{grid-item-card} [Plant](reference/plant.rst)

Model a whole stellarator power plant, from the plasma to the cost of electricity.
:::

:::{grid-item-card} [Optimization](reference/assemblies.rst)

Connect models into one design and optimize it under your constraints.
:::
::::

## Start building

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} [Quickstart](quickstart.ipynb)

Compute a field, evaluate a power plant and take a derivative of each.
:::

:::{grid-item-card} [Fields and field lines](tutorials/fields_and_field_lines.ipynb)

Add the fields of two conductors and trace the field lines.
:::

:::{grid-item-card} [Check a coil for buildability](tutorials/coil_buildability.ipynb)

Check the bends, the field, the forces and the conductor of one coil against their limits.
:::
::::

## Resources

::::{grid} 1 2 2 4
:gutter: 3

:::{grid-item-card} [Reference](reference/index.md)

Look up any function, with its arguments, their units and what it returns.
:::

:::{grid-item-card} [Validation](concepts/validation-terms.md)

See how BForge is checked against other codes and published numbers.
:::

:::{grid-item-card} [Roadmap](investigation.md#releases)

See what each release adds and what comes next.
:::

:::{grid-item-card} [Citing](https://github.com/SoldierSacha/BForge/blob/main/CITATION.cff)

Cite BForge in your work with its citation file.
:::
::::

## Example

```pycon
>>> import jax
>>> import bforge
>>> circle = [
...     [0.0, 0.0, 0.0],  # the constant term: the centre of the coil
...     [0.0, 2.0, 0.0],  # the sine term: y = 2 sin(phi)
...     [2.0, 0.0, 0.0],  # the cosine term: x = 2 cos(phi)
... ]
>>> def peak_field(winding_pack_width):
...     """Largest field on the conductor of the coil, in T."""
...     fields = bforge.winding_pack_peak_field(
...         curve_coefficients=circle,
...         point_count=64,
...         coil_current=1.0e6,
...         winding_pack_width=winding_pack_width,
...         winding_pack_ratio=1.0,
...         winding_pack_rotation=0.0,
...         side_point_count=9,
...     )
...     return fields.max()
>>> float(peak_field(0.1))
3.7345
>>> float(jax.grad(peak_field)(0.1))
-35.14

```

`circle` holds the Fourier coefficients of the centre line of a coil, in m. Each row is
one term of a series in the curve parameter `phi`, which runs from 0 to 2π once around
the coil, and each column is one of `x`, `y` and `z`. These three rows make a circle of
radius 2 m in the plane `z = 0`.

`peak_field` gives the largest magnetic field on the conductor, in T. The coil carries
1 MA in a square winding pack of the width that you pass. The first number is that
field for a pack 0.1 m wide. The second is its exact derivative with respect to the
width, in T/m. The field falls as you spread the same current over a wider pack.

## Status

BForge is in early development, and its public interface is not yet stable. The
magnetic fields and the plant model are released. The coil models are release 3, which
is under way. BForge is released under the Apache License 2.0.

:::{card} [Next: Install](install.md)

Install BForge with `pip` or `uv` and check that it works.
:::

```{toctree}
:hidden:

install
quickstart
tutorials/index
concepts/index
reference/index
records
```
