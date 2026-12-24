# Install

::::{tab-set}

:::{tab-item} pip
```bash
pip install git+https://github.com/SoldierSacha/BForge.git
```
:::

:::{tab-item} uv
```bash
uv add git+https://github.com/SoldierSacha/BForge.git
```
:::
::::

You need Python 3.12 or newer. BForge is not on PyPI yet, so you install it from its
repository. The install brings JAX, NumPy and SciPy with it, and nothing else.

## Check the installation

```pycon
>>> import bforge
>>> magnetic_field = bforge.loop_magnetic_field(
...     position=[[0.0, 0.0, 0.0]],
...     coil_radius=1.0,
...     coil_current=1.0,
... )
>>> float(magnetic_field[0, 2])
6.2832e-07

```

This is the field at the centre of a loop of radius 1 m that carries 1 A, in T. It is
half the vacuum permeability.

`position` holds one point in each row, as `(x, y, z)` in m. The result has one row for
each point, and `[0, 2]` takes the `z` component at the first one.

Importing `bforge` switches JAX to 64-bit mode for your whole process.
[Conventions](concepts/conventions.md) says why.

## Run on a GPU

BForge runs on your processor as installed here. To run it on a graphics card, follow
[the installation guide of JAX](https://docs.jax.dev/en/latest/installation.html).

## Install for development

```bash
git clone https://github.com/SoldierSacha/BForge.git
cd BForge
uv sync
uv run pytest
```

`uv sync` creates the environment, with the tools of the tests and the checks.
`uv run pytest` runs the tests.

## Build the documentation

```bash
uv run --group docs sphinx-build --fail-on-warning docs output/docs
```

The command builds this site into `output/docs` and treats every warning as an error.
The tools of the site are a dependency group of their own, which `--group docs` adds.

:::{card} [Next: Quickstart](quickstart.ipynb)

Compute a field, evaluate a power plant and take a derivative of each.
:::
