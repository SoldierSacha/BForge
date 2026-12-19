# Install

BForge requires Python 3.12 or newer. It depends on JAX, NumPy and SciPy and on nothing
else, and the install brings them with it.

BForge is not on PyPI yet, so it is installed from its repository.

## To use it

With `pip`, in an environment of your own:

```bash
pip install git+https://github.com/SoldierSacha/BForge.git
```

With [uv](https://docs.astral.sh/uv/), in a project of your own:

```bash
uv add git+https://github.com/SoldierSacha/BForge.git
```

Then check the install with the field at the centre of a loop of radius 1 m that carries
1 A, which is half the vacuum permeability, in T:

```pycon
>>> import bforge
>>> float(bforge.loop_magnetic_field([[0.0, 0.0, 0.0]], 1.0, 1.0)[0, 2])
6.2832e-07

```

Importing `bforge` switches JAX to 64-bit mode for the whole process.
[Conventions](concepts/conventions.md) says why. JAX runs on the processor as installed
here. To run it on a graphics card, follow
[the installation guide of JAX](https://docs.jax.dev/en/latest/installation.html).

## To work on it

Clone the repository and let uv create the environment, with the tools of the tests and
the checks:

```bash
git clone https://github.com/SoldierSacha/BForge.git
cd BForge
uv sync
uv run pytest
```

The tools that build this site are a dependency group of their own. To build the site
into `output/docs`, with every warning an error:

```bash
uv run --group docs sphinx-build --fail-on-warning docs output/docs
```
