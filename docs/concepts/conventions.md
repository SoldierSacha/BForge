# Conventions

Every function of BForge follows the same few conventions. They are stated once here, and
the page of a function in the [reference](../reference/index.md) says only what is its
own.

## One namespace

Everything public comes from `import bforge`. A name that `bforge` does not export is
private, whatever module it lives in, and can change without notice.

## SI units, with no exception

Every argument and every result is in SI units: W, m, T, A, J, m^-3. There is no MW, no
10^20 m^-3 and no keV inside the library or at its edge. Four rules follow from that.

- A plasma temperature is the energy `k_B T` in J. The constant
  {py:data}`bforge.KEV` is one kiloelectronvolt in J, so a temperature of 15 keV is
  written `15 * bforge.KEV`.
- The temperature of a conductor is in K.
- A cost is in US dollars of 2010, and a cost of energy in dollars per J. Multiplying one
  by {py:data}`bforge.MEGAWATT_HOUR` gives dollars per MWh.
- A rate per year is given per s. The constant {py:data}`bforge.YEAR` is the year of the
  cost model in s, so 7.8% per year is written `0.078 / bforge.YEAR`.

```pycon
>>> import bforge
>>> ion_temperature = 15 * bforge.KEV
>>> float(bforge.deuterium_tritium_reactivity(ion_temperature))
2.74e-22

```

The page of each function gives the unit of every argument and of the result.
{py:data}`bforge.MU_0` is the CODATA 2022 value of the vacuum permeability, which has
been a measured quantity since 2019, and not `4e-7 * pi`.

## Points and vectors have shape `(N, 3)`

A set of `N` points, or of `N` vectors, is an array of shape `(N, 3)` in Cartesian
`(x, y, z)`. A single point has shape `(1, 3)`, not `(3,)`, and the result for it has
shape `(1, 3)` too.

```pycon
>>> centre = [[0.0, 0.0, 0.0]]
>>> magnetic_field = bforge.loop_magnetic_field(centre, 1.0, 1.0)
>>> magnetic_field.shape
(1, 3)

```

A function checks the shape of its points and vectors and raises `ValueError` for a
wrong one. It does not check its scalar arguments: the page of the function says what a
value without physical meaning gives, such as a negative radius.

```pycon
>>> bforge.loop_magnetic_field([0.0, 0.0, 0.0], 1.0, 1.0)
Traceback (most recent call last):
    ...
ValueError: position must have shape (N, 3), got (3,)

```

Plasma and plant quantities, such as temperatures, densities, powers and sizes, are
scalars. A function of them broadcasts over arrays of them.

## Arrays in, JAX arrays out, in `float64`

A function that computes a quantity accepts lists, NumPy arrays and JAX arrays, and
returns a JAX array. Every result is computed and returned as `float64`, and an input of
lower precision is converted first.

JAX computes in 32-bit unless its 64-bit mode is on. Importing `bforge` switches that
mode on for the whole process, so other JAX code in the same process computes in 64-bit
too.

## Differentiated, vectorized and compiled by JAX

The library computes with `jax.numpy`, so `jax.grad`, `jax.jacfwd`, `jax.vmap` and
`jax.jit` apply to every function that computes a quantity. {py:func}`bforge.optimize`
is not one of them: its models run under JAX, but the optimizer does not, as its
docstring says. The derivative below is that of the field at the centre of a loop with
respect to the radius of the loop, which is
`-MU_0 * coil_current / (2 * coil_radius**2)`.

```pycon
>>> import jax
>>> def central_field(coil_radius):
...     return bforge.loop_magnetic_field([[0.0, 0.0, 0.0]], coil_radius, 1.0)[0, 2]
>>> float(jax.grad(central_field)(1.0))
-6.2832e-07

```

An argument that sets the shape of a result, such as the `point_count` of a curve, is a
Python integer and not a traced value when a function is compiled.

## Where there is no result: `nan` or `inf`, never an exception

Where a field diverges, as at a point on a conductor, the result for that point is `nan`
or `inf`. A point of the right shape that lies outside the domain of a function gets
`nan`. Neither raises an exception or emits a warning, so one such point does not stop
the evaluation of the others.

```pycon
>>> on_the_conductor = [[1.0, 0.0, 0.0]]
>>> bool(jax.numpy.isnan(bforge.loop_magnetic_field(on_the_conductor, 1.0, 1.0)).all())
True

```

## Magnitudes from 1e-30 to 1e30

The overflow or the underflow of an intermediate value does not spoil a result while
every input is zero or has a magnitude between 1e-30 and 1e30 in SI units. Outside that
range a result can overflow or underflow, and NumPy's floating-point warnings can
appear.

## Curves, coils and coil sets

The centre line of a coil is a closed curve given by Fourier coefficients, an array of
shape `(M, 3)` in m with one column for each of `x`, `y` and `z`. Row 0 is the constant
term, row `2n - 1` the coefficient of the sine of order `n` and row `2n` that of the
cosine, which is the order in which SIMSOPT stores a `CurveXYZFourier`.
{py:func}`bforge.curve_position` states it in full. A circle of radius 2 m about the
`z` axis is

```pycon
>>> circle = [[0.0, 0.0, 0.0], [0.0, 2.0, 0.0], [2.0, 0.0, 0.0]]
>>> float(bforge.curve_length(circle, 8))
12.566371

```

A quantity along a curve is given at `point_count` points, at equal steps of the curve
parameter, and an integral along a curve is a sum over those points.

A coil set is one array of shape `(C, M, 3)`, with one such array of coefficients for
each of its `C` coils and rows of zeros for a coil of lower order. One array can be
differentiated and mapped over, which a list of arrays cannot.

A coil with a finite conductor has a rectangular winding pack around its centre line,
given by three numbers: `winding_pack_width`, the side along the normal of the pack,
`winding_pack_ratio`, that side over the other, and `winding_pack_rotation`, the angle by
which the pack is turned about the tangent. {py:func}`bforge.winding_pack_normal` defines
the frame.

## Names of quantities

A quantity has one name in every function, in every document and in every example:
`major_radius`, `coil_current`, `peak_coil_field`. The names are listed, with their
units, in the [names of quantities](../quantities.md), and
[Named quantities and assemblies](quantities-and-assemblies.md) says what rests on them.

## What a docstring states

The page of a function is its docstring. It gives the equation that the function
computes and its source, each argument and result with its unit, what a value outside
the domain gives, and in one sentence the range in which the source holds. Where a
source states no range, the docstring says so. How a source came by its numbers and how
the function compares with other codes is said once, in the
[validation record](../validation.md).
