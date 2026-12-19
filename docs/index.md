# BForge

BForge is an open-source Python library for designing and optimizing fusion reactors,
starting with stellarators. It is built on [JAX](https://docs.jax.dev/), so what it
computes can be differentiated: a field with respect to the shape of a coil, the net
electric power of a plant with respect to each of its inputs.

```pycon
>>> import jax
>>> import bforge
>>> circle = [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0]]
>>> def peak_field(winding_pack_width):
...     """Largest field on a coil of radius 2 m with 1 MA in a square pack, in T."""
...     fields = bforge.winding_pack_peak_field(circle, 64, 1.0e6, winding_pack_width, 1.0, 0.0, 9)
...     return fields.max()
>>> float(peak_field(0.1))
3.7345
>>> float(jax.grad(peak_field)(0.1))
-35.14

```

The first number is the largest magnetic field, in T, that the model of the winding
pack gives on the conductor of a circular coil. The second is the exact derivative of
that value with respect to the width of the conductor, in T/m: the field falls as the
same current is spread over a wider pack.

## What it holds

| Area | What you can compute |
|---|---|
| [Magnetic fields](reference/fields.rst) | Fields of circular loops and of coils made of straight segments, field lines and Poincaré sections |
| [Plant model](reference/plant.rst) | A model of a whole stellarator power plant at low fidelity, from the plasma power balance to the cost of electricity, evaluated and differentiated as one |
| [Coil models](reference/coil-geometry.rst) | Coils as Fourier curves with a winding pack: their field on the conductor, forces, inductance, the margin and the strain of a superconductor, the protection against a quench, clearances and bend radius |
| [Coil sets](reference/coil-sets.rst) | The same for the coils of a whole stellarator, with the flux that they leave through a plasma boundary |
| [Assemblies](reference/assemblies.rst) | Models joined by the names of their quantities, and constrained optimization with exact derivatives |

## Where to start

- **You need a field, and nothing compiled.** [Install](install.md) BForge, then follow
  [Fields and field lines](tutorials/fields_and_field_lines.ipynb).
- **You want to see the whole in five minutes.** The [quickstart](quickstart.ipynb) computes
  a field, evaluates a plant and takes a derivative.
- **You design coils.** [One coil checked for buildability](tutorials/coil_buildability.ipynb)
  goes from the shape of a coil to the limits of its conductor.
- **You want to know why to trust the numbers.** Read
  [what a validation promises](concepts/validation-terms.md), then
  [the scope and limits of each model](concepts/scope-and-limits.md).

## Status

BForge is in early development. Its public interface is not yet stable, and most of the
platform that it aims at does not exist yet. The magnetic fields and the plant model are
released. The coil models are release 3, which is under way: the pages of its functions
are in the reference, and guides on the optimizer, on the optimization of a coil set and
on the feedback from the coils to the plant follow when it is done. The
[roadmap](investigation.md) says what comes after.

BForge is released under the Apache License 2.0. To cite it, use the metadata of
[`CITATION.cff`](https://github.com/SoldierSacha/BForge/blob/main/CITATION.cff).

```{toctree}
:hidden:

install
quickstart
tutorials/index
concepts/index
reference/index
records
```
