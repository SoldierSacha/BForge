# Reference

Look up any public name of BForge. Every one comes from `import bforge`.

::::{grid} 1 2 2 3
:gutter: 3

:::{grid-item-card} [Magnetic fields and field lines](fields.rst)

Compute the field and the vector potential of loops and of coils of straight segments, and trace field lines.
:::

:::{grid-item-card} [Coil geometry](coil-geometry.rst)

Describe a coil by its centre line and its winding pack, and compute the field in the pack, the bend radius and the clearances.
:::

:::{grid-item-card} [Coil forces and energy](coil-forces.rst)

Compute the force on a coil, the inductance of coils and the energy that they store.
:::

:::{grid-item-card} [Coil sets and the plasma boundary](coil-sets.rst)

Compute the field and the forces of a whole coil set, and the flux that it leaves through a plasma boundary.
:::

:::{grid-item-card} [Superconductor and quench](superconductor.rst)

Compute the strain of a wound tape, and the discharge and the hot spot after a quench.
:::

:::{grid-item-card} [Plant models](plant.rst)

Compute each part of a power plant, from the plasma and the fusion power to the cost.
:::

:::{grid-item-card} [Assemblies and optimization](assemblies.rst)

Join models by name and optimize a design under constraints.
:::

:::{grid-item-card} [Constants](constants.rst)

Use the constants of the library, in SI units.
:::

:::{grid-item-card} [Names of quantities](../quantities.md)

Find every name that a function takes or returns, with its unit.
:::
::::

The reference is generated from the docstrings of the library, so it says what the code
says. Each function and class has a page of its own, and the constants share one. The
page of a function is its docstring: the unit of every argument and of the result, the
equation and its source where it has one and, for most, what a value outside its domain
gives and an example that the tests run.

The names are grouped by topic and not by file, since the files do not show in the
namespace.

```{toctree}
:hidden:

fields
coil-geometry
coil-forces
coil-sets
superconductor
plant
assemblies
constants
Names of quantities <../quantities>
```
