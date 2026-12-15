# Contributing to PorousMediaLab

Contributions, bug reports, and documentation improvements are welcome. Open a pull request or issue on [GitHub](https://github.com/biogeochemistry/PorousMediaLab/issues), or contact Igor Markelov at `is.markelov@gmail.com`.

Areas where contributions are especially helpful:

- Sensitivity and verification benchmarks
- Coupling unsaturated flow to reactive transport ([#82](https://github.com/biogeochemistry/PorousMediaLab/issues/82))
- Thermodynamic and geochemical equilibrium extensions
- Example workflows and documentation

## Development setup (Poetry)

1. Install Python 3.10 or higher.
2. Install [Poetry 2.x](https://python-poetry.org/docs/#installation).
3. Clone the repository and install dependencies:

```bash
git clone https://github.com/biogeochemistry/PorousMediaLab
cd PorousMediaLab
poetry install
```

Optional extras and dependency groups:

```bash
poetry install -E fast            # Optional Numba compiled reaction backend
poetry install -E export          # Optional xarray export support
poetry install --with notebooks   # Jupyter, to open notebooks downloaded from the gallery
```

To activate the Poetry virtual environment in your shell:

```bash
eval $(poetry env activate)
```

### Manual pip setup

If you prefer not to use Poetry:

```bash
pip install numpy numexpr scipy matplotlib seaborn h5py pytest pytest-cov pyyaml
pip install -e .
```

## Running tests and checks

Run the full test suite:

```bash
poetry run pytest tests/ -v
```

Run with coverage:

```bash
poetry run pytest tests/ --cov=porousmedialab --cov-report=term-missing
```

Validate runnable snippets in `README.md`:

```bash
MPLBACKEND=Agg poetry run python tools/check_readme_snippets.py README.md --timeout 10
```

Regenerate the light and dark README hero figures:

```bash
MPLBACKEND=Agg poetry run python docs/scripts/readme_figures.py
```

## Building the documentation

The site needs Python 3.12 or newer and its own virtual environment:

```bash
python3.12 -m venv .venv-docs
.venv-docs/bin/pip install -e ".[export]" -r docs/requirements.txt
make docs PYTHON=.venv-docs/bin/python                         # gallery in quick mode
make docs PYTHON=.venv-docs/bin/python PML_EXAMPLE_MODE=full   # as published
```

The site is written to `docs/_build/html`. Each gallery example in `examples/gallery/` also runs on its own: `python examples/gallery/column/plot_sediment_diagenesis.py`.

## Makefile commands

The repository provides a `Makefile` for common tasks:

```bash
make install       # Install dependencies via Poetry
make test          # Run test suite
make benchmark     # Run performance optimization benchmark
make benchmark-ode # Run ODE solver benchmark
make build         # Build sdist and wheel
make release       # Show GitHub Release publishing instructions
make clean         # Remove build, docs and cache artifacts
make docs          # Build the documentation site with the executed gallery
make readme-figures # Regenerate the README hero figures
```

## Publishing a release

Set up a [PyPI Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) for the `porousmedialab` project once with these GitHub Actions settings:

| PyPI field | Value |
| --- | --- |
| Owner | `biogeochemistry` |
| Repository name | `PorousMediaLab` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

In GitHub, create the `pypi` environment and select **Selected branches and tags** under **Deployment branches and tags**. Add a **Tag** rule with the pattern `v*`.

After CI passes on the release commit on `master`, publish a GitHub Release with a matching version tag such as `v4.30.0`. Set the GitHub pre-release flag for pre-release versions such as `v4.31.0rc1`. The `publish.yml` workflow builds the distributions, smoke-tests the installed wheel, and uploads the distributions to PyPI using OIDC.
