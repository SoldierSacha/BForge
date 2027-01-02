# Named quantities and assemblies

BForge has no plant object that carries hidden state. It has functions, each of which
computes one quantity, and names that connect them. This page shows you how that works,
from two functions to a whole plant.

## Give each quantity one name

The major radius of the plasma is `major_radius` in every function that takes it, in the
tests, in the documents and in these pages. The
[names of quantities](../quantities.md) list every name with its unit. A check that
runs with every commit rejects a parameter of a public function that is not listed
there.

A function that computes a quantity is usually named after it:
{py:func}`bforge.plasma_beta` computes `plasma_beta`. A model's parameter names are
therefore the quantities it needs, and that is all an assembly has to know.

## Join models with `assemble`

```pycon
>>> import bforge
>>> plasma = bforge.assemble(
...     {
...         "plasma_volume": bforge.torus_volume,
...         "thermal_energy": bforge.thermal_energy,
...         "plasma_beta": bforge.plasma_beta,
...     }
... )
>>> plasma.outputs
('plasma_volume', 'thermal_energy', 'plasma_beta')
>>> print("\n".join(plasma.inputs))
major_radius
minor_radius
core_electron_density
core_ion_density
core_electron_temperature
core_ion_temperature
density_peaking
temperature_peaking
magnetic_field_strength

```

You give {py:func}`bforge.assemble` each model under the name of the quantity that it
computes. Where a parameter of one model is the quantity of another, `assemble` connects
the two, and what no model computes becomes an input.

## Evaluate an assembly

```pycon
>>> design = {
...     "major_radius": 22.0,
...     "minor_radius": 1.8,
...     "core_electron_density": 2.9e20,
...     "core_ion_density": 2.6e20,
...     "core_electron_temperature": 15 * bforge.KEV,
...     "core_ion_temperature": 15 * bforge.KEV,
...     "density_peaking": 0.35,
...     "temperature_peaking": 1.2,
...     "magnetic_field_strength": 5.5,
... }
>>> values = plasma.evaluate(design)
>>> float(values["plasma_beta"])
0.043066

```

The result of `assemble` is an {py:class}`bforge.Assembly`. Its `evaluate` takes a value
for each input and returns the inputs and every computed quantity by name. The order of
the models does not matter: the assembly works out an order in which every quantity is
computed before it is needed.

An input that is missing, and a value for a name that is no input, raise `ValueError`,
so a misspelt name does not pass in silence.

## Add a model of your own

```pycon
>>> def core_ion_density(core_electron_density):
...     """Total ion density on the axis, in m^-3."""
...     return 0.9 * core_electron_density
>>> tied = bforge.assemble(
...     {
...         "plasma_volume": bforge.torus_volume,
...         "thermal_energy": bforge.thermal_energy,
...         "plasma_beta": bforge.plasma_beta,
...         "core_ion_density": core_ion_density,
...     }
... )
>>> "core_ion_density" in tied.inputs
False

```

A model need not come from BForge. Any function whose parameters are names of quantities
can join an assembly, and a model that is named after an input replaces that input.
Here the ion density follows the electron density, so it is no longer an input.

## Fix an argument

```pycon
>>> from functools import partial
>>> fixed_volume = partial(bforge.torus_volume, minor_radius=1.8)
>>> fixed = bforge.assemble({"plasma_volume": fixed_volume})
>>> fixed.inputs
('major_radius',)

```

A parameter with a default value is not a quantity and keeps its default, so
`functools.partial` fixes an argument.

## Avoid a loop of models

```pycon
>>> bforge.assemble(
...     {
...         "side": lambda area: area**0.5,
...         "area": lambda side: side**2,
...     }
... )
Traceback (most recent call last):
    ...
ValueError: models depend on each other in a loop: side -> area -> side

```

Models that need each other's quantities in a loop cannot be ordered, and `assemble`
says which they are. The page of {py:func}`bforge.assemble` says how a loop is resolved.

## Differentiate through an assembly

```pycon
>>> import jax
>>> def beta(magnetic_field_strength):
...     inputs = {
...         **design,
...         "magnetic_field_strength": magnetic_field_strength,
...     }
...     return plasma.evaluate(inputs)["plasma_beta"]
>>> float(jax.grad(beta)(5.5))
-0.015661

```

An assembly is made of JAX functions, so JAX differentiates through all of it. The
example is the derivative of the plasma beta with respect to the field strength, at the
design above. Beta goes as the inverse square of the field strength, so this is minus
twice the beta over the field strength. The derivative is exact: it is not a difference
of two evaluations.

## Use the assemblies that BForge ships

```pycon
>>> plant = bforge.stellarator_plant()
>>> "major_radius" in plant.inputs
True
>>> plant.outputs[-1]
'cost_of_electricity'

```

Two functions return an assembly of the library's own models.

- {py:func}`bforge.stellarator_plant` joins the models of a stellarator power plant,
  from the size, the field and the plasma of a design to its net electric power and its
  cost of electricity.
- {py:func}`bforge.stellarator_coils` joins the models of the coils of a stellarator,
  from the coils of half a field period to the field that they leave across the plasma
  boundary, the loads on their conductors and the room between them.

Both take `extra_models`, which adds models and replaces those of the same name, as
above. The quantities of the coils have the names of the plant's, such as
`peak_coil_field` and `stored_magnetic_energy`.

A plant is sized around a published stellarator configuration. A quantity of that
configuration at its reference size has `reference_` in front of its name, as in
`reference_major_radius`, and the models scale it to the size of the design.

## State your requirements yourself

An assembly evaluates its models at the inputs that you give it, and enforces nothing.
It does not check that the plasma is in steady state, that the radial build fits between
the plasma and the coils, or that the superconductor carries its current. Each of those
is a comparison of two of its quantities, which you state as a requirement of your
design. The pages of {py:func}`bforge.stellarator_plant` and
{py:func}`bforge.stellarator_coils` name the requirements that their quantities are made
for.

:::{card} [Next: Validation](validation-terms.md)

See what each comparison with another code promises.
:::
