<h1>
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/bforge-logo-dark.svg">
    <img alt="BForge" src="docs/assets/bforge-logo-light.svg" width="280">
  </picture>
</h1>

An open-source platform for designing and optimizing fusion reactors, starting with
stellarators.

BForge is in early development: the public API is not yet stable, and most of the
platform does not exist yet. [`docs/proposal.md`](docs/proposal.md) describes the
vision, and [`docs/investigation.md`](docs/investigation.md) has the roadmap, which
says what each release delivers.

[`docs/validation.md`](docs/validation.md) compares the model of a stellarator plant
with the PROCESS systems code and with a published design, and
[`examples/`](examples/) holds a notebook on what limits the net electric power and the
size of a plant.

## Conventions

- SI units everywhere: positions in m, currents in A, magnetic fields in T.
- Points and vectors are arrays of shape `(N, 3)` in Cartesian `(x, y, z)`
  coordinates. A single point has shape `(1, 3)`.
- BForge is built on [JAX](https://docs.jax.dev/), so its functions that compute a
  quantity can be differentiated. They accept NumPy or JAX arrays and return JAX
  arrays.
- Importing `bforge` switches JAX to 64-bit mode for the whole process, because every
  result is computed and returned as `float64`.

## Installation

BForge requires Python 3.12 or newer. Install it from source with
[uv](https://docs.astral.sh/uv/):

```bash
git clone https://github.com/SoldierSacha/BForge.git
cd BForge
uv sync
```

## Development

```bash
uv run pre-commit install  # run every check but the tests on each commit
uv run pytest              # tests only

# Every check, as CI runs them: ruff, mypy, pylint, pytest, numpydoc, gitleaks.
# The manual stage adds the tests and the gitleaks scan of the git history.
uv run pre-commit run --all-files --hook-stage manual
```

## Citation

If you use BForge in your research, please cite it using the metadata in
[`CITATION.cff`](CITATION.cff), or the "Cite this repository" button on GitHub.

## License

BForge is released under the [Apache License 2.0](LICENSE).
