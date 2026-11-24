# BForge

Magnetic field tools for fusion devices.

BForge is in early development: the public API is not yet stable.

## Conventions

- SI units everywhere: positions in m, currents in A, magnetic fields in T.
- Points and vectors are NumPy arrays of shape `(N, 3)` in Cartesian `(x, y, z)`
  coordinates. A single point has shape `(1, 3)`.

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
uv run pre-commit install          # run all checks on every commit
uv run pre-commit run --all-files  # ruff, mypy, pylint, pytest, numpydoc, gitleaks
uv run pytest                      # tests only
```

## Citation

If you use BForge in your research, please cite it using the metadata in
[`CITATION.cff`](CITATION.cff), or the "Cite this repository" button on GitHub.

## License

BForge is released under the [MIT License](LICENSE).
