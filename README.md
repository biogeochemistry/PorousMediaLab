[![PyPI version](https://img.shields.io/pypi/v/porousmedialab.svg)](https://pypi.org/project/porousmedialab/)
[![GitHub issues](https://img.shields.io/github/issues/biogeochemistry/PorousMediaLab.svg)](https://github.com/biogeochemistry/PorousMediaLab/issues)
[![GitHub forks](https://img.shields.io/github/forks/biogeochemistry/PorousMediaLab.svg)](https://github.com/biogeochemistry/PorousMediaLab/network/members)
[![GitHub stars](https://img.shields.io/github/stars/biogeochemistry/PorousMediaLab.svg)](https://github.com/biogeochemistry/PorousMediaLab/stargazers)
[![GitHub license](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/biogeochemistry/PorousMediaLab/blob/master/LICENSE)
[![Twitter](https://img.shields.io/twitter/url/https/github.com/biogeochemistry/PorousMediaLab.svg?style=social)](https://twitter.com/intent/tweet?text=Check%20out%20PorousMediaLab%20https://github.com/biogeochemistry/PorousMediaLab)
[![DOI](https://zenodo.org/badge/78385496.svg)](https://zenodo.org/badge/latestdoi/78385496)

# PorousMediaLab

The toolbox for batch and 1D reactive transport modelling in porous media aimed at the easiness of use for the user without computational background.

## What's New in v4.0.0

- Column transport conserves mass with depth-varying porosity and accounts for advection at flux boundaries. Existing `flux` and `neumann` runs can produce different results. Use the new `danckwerts` boundary type to prescribe total inward flux.
- Column boundary flux estimates now use gradients at the boundary nodes. Columns apply Henry partitioning and acid-base speciation after reactions, which can change stored concentrations.
- Calibration scores matched observations at every registered depth. Metric formulas, input validation, and seeded random sequences have changed. Species registration rejects invalid or duplicate names, and HDF5 loading returns UTF-8 strings as `str`.
- Richards flow conserves water on non-uniform grids, and column models can opt into Strang splitting. SciPy solvers accept configurable tolerances, and reaction solvers support signed rates.

See the [changelog](https://github.com/biogeochemistry/PorousMediaLab/blob/master/CHANGELOG.md) for all changes and migration details.

## What's New in v3.0.0

**Numerical-correctness fixes and a leaner, faster solver**

- Restored true 4th/5th-order accuracy for the `rk4` and `butcher5` ODE solvers — a stage-arithmetic bug had silently reduced both to first-order (Euler) accuracy
- Unified negative-value clipping across all ODE paths via a per-species `allow_negative` flag (`Temperature` auto-enrolled), so legitimately negative variables survive on the default solver
- ~4x faster column transport via cached LU factorization; vectorized van Genuchten functions and rate reconstruction
- Dropped the `scikit-learn` dependency; accessing an unknown species/attribute now raises `AttributeError`
- Expanded regression coverage for the numerical solvers

## What's New in v2.2.0

**Robustness and maintainability** improvements with expanded test coverage:

- Behavior-preserving refactor of the core ODE/PDE solver and class contracts (boundary conditions, flux estimators, acid-base updates)
- Removed dead `element.py` and legacy Python 2 compatibility code
- Test suite expanded to 389 tests with characterization, golden-value and contract coverage

## What's New in v2.1.1

**Correctness and packaging hardening** for solver setup and release artifacts:

- Adds division-by-zero guards and a diffusion stability warning, and validates time and spatial grids to prevent silently shifted `dt` and `dx`
- Fixes ODE derivative ordering, `Batch` solver dispatch, flux estimators, and calibration depth comparisons
- Removes obsolete binary build artifacts and legacy upload scripts from the source distribution

## What's New in v2.1.0

**2.4x overall performance improvement** with optimized rate reconstruction:

- Vectorized `reconstruct_rates()` method - 45x faster
- Enabled numexpr multi-threading for parallel rate expression evaluation
- Pre-allocated arrays in hot loops to reduce memory overhead

## What's New in v2.0.0

**6-60x faster reaction integration** with the new vectorized ODE solver:

- Reactions are now solved using a vectorized approach that processes all spatial points simultaneously
- Uses `scipy.integrate.solve_ivp` with LSODA method (auto-detects stiffness)
- Backward compatible: use `ode_method='scipy_sequential'` for the old behavior

| Spatial Points | Species | Speedup |
|----------------|---------|---------|
| 50 | 2 | 13x |
| 100 | 3 | 23x |
| 500 | 5 | 62x |

## Calibration

Fit model parameters to measurements with parameter uncertainty and local
sensitivity. See the [Calibration Guide](docs/calibration-guide.md).

# How to use

Start with the [documentation](https://biogeochemistry.github.io/PorousMediaLab/) and [example notebooks](https://github.com/biogeochemistry/PorousMediaLab/tree/master/examples).

## Quick start

```python
from porousmedialab import Column, Fixed, TotalFlux
from porousmedialab.kinetics import monod

column = Column(length=25, dx=0.2, tend=1, dt=1e-3, w=0.2, porosity=0.9)
column.add_species('O2', D=368, init_conc=0, top=Fixed(0.231))
column.add_species('OM', D=20, init_conc=15, phase='solid', top=TotalFlux(180))
column.constants.update(k=1, Km=0.02)
column.add_reaction('R', 'OM + O2 ->', 'k * OM * ' + monod('O2', 'Km'), per='solid')
column.solve()
```

Species are aqueous by default when you omit `theta`, `phase='solid'` uses
`1 - porosity`, and omitted boundaries use `NoFlux()` (zero diffusive flux).

# Installation using pip

- Install Python version 3.10 or higher ([click](https://www.python.org/downloads/));
- To install the toolbox run ```pip install porousmedialab jupyter```
- In terminal run ```jupyter notebook```;
- You will see the folders in your home folder. You can navigate in any folder and create a new notebook with your model.

## Fast reaction backend

Install the optional Numba engine with `pip install 'porousmedialab[fast]'`.
Select it when constructing a `Batch` or `Column`.

```python
from porousmedialab import Batch, reaction_backend

model = Batch(1.0, 0.01, ode_method='batched_stiff', N=64,
              reaction_backend='compiled', reaction_threads=1)
model.add_species('A', 1.0)
model.dcdt['A'] = '-A'
reaction_backend.prepare(model)  # Warm the dispatcher and disk cache before solving.
model.solve()
```

NumPy ROS3 is the default. When compilation or a live binding prevents use
of the optional engine, the solver warns and uses NumPy ROS3. The last engine
and its fallback reason are available in `model.reaction_solver_stats`.

Set `reaction_threads` above 1 to parallelize across nodes. The serial
dispatcher leaves Numba's thread pool uninitialized. Use the `spawn` or
`forkserver` multiprocessing start method if the parent has used a threaded
dispatcher or may be compiling a reaction kernel. `fork` requires a quiescent
parent with no concurrent Numba compilation.

# Development installation using Poetry

- Install Python version 3.10 or higher ([click](https://www.python.org/downloads/));
- Install Poetry 2.x ([click](https://python-poetry.org/docs/#installation));
- Clone this repository: ```git clone https://github.com/biogeochemistry/PorousMediaLab```
- Navigate to the project folder: ```cd PorousMediaLab```
- Install dependencies: ```poetry install``` (add ```--with notebooks``` to run example Jupyter notebooks)
- Run tests: ```poetry run pytest```
- Activate the virtual environment: ```eval $(poetry env activate)``` (or run ```poetry env activate``` to print the activation command for your shell)

### Implicit pH coupling

Pass `ph_coupling='implicit'` with `ode_method='batched_stiff'` on a
`Batch`, `Column`, or `Column.from_grid()` when pH-dependent reactions
turn over enough protons in one step to change the buffer appreciably.
The NumPy and compiled engines solve charge balance at every reaction
evaluation and differentiate through that equilibrium. Each evaluation
costs more. The default `ph_coupling='operator_split'` holds pH and
speciation fixed during each reaction stage.

Implicit coupling requires at least one charged component, a total-form acid
(`total=`) or read-only ion (`read_only=True`, including a background charge
tracer). Use only non-redistributing acid-base components and keep the net
reaction term for `pH` zero. Rates can read `pH`, registered water diagnostics
and generated speciated concentrations. Temperature-dependent pKa and pKw can
still be updated with `set_constants()`.

Implicit pH coupling operates within the reaction stage. Transport and
reactions still advance in separate stages, so the outer step size and
diffusivity refresh schedule can affect the position of a shallow mineral
front. In the Storefjorden sediment case, implicit coupling removed the
daily pH oscillation, while siderite precipitation with limited iron
buffering could still produce a shallow high-pH plateau. The acceptance
checks use cycle detection and conservation.

## Checking a model before and after a run

Use `model.check()` to inspect transport and explicit reaction limits before
solving. After a run, `model.mass_balance()` shows whether the recorded
exchanges account for the change in each species inventory.

Before the first step, `solve()`, `step()` and `check()` parse every `rates`,
`dcdt` and `functions` entry. Unknown names, syntax errors and rates used before
their definition raise `ExpressionError` with the entry, the position and the
closest known names. `solve()` and `step()` list rates and constants that no
expression uses in an `UnusedNameWarning` when the set changes. `check()`
reports them in `unused_rates` and `unused_constants`.

## Declaring units

Declare the units a model uses to label plots, `check()` and `mass_balance()`
reports and saved HDF5 files. The numerics do not change.

```python
from porousmedialab import Column

column = Column(25, 0.2, 1, 0.001, units=dict(length='cm', time='yr', concentration='mmol/L'))
D = column.convert(1e-9, 'm2/s')  # 315.576 cm2/yr
```

`convert()` raises `ValueError` for an unknown unit, a dimension mismatch (for
example, `mol/L` to `mg/L`) or a required model unit that is undeclared. A year
is the Julian year of 365.25 days.

## Exporting results

After a run, `model.to_xarray()` returns an `xarray.Dataset` and
`model.to_dataframe()` returns a long `pandas.DataFrame`. Both copy the stored
arrays. Call `reconstruct_rates()` first to get reaction rates evaluated at
the stored concentrations. Adaptive solvers store zeros until reconstruction.

```python
column.reconstruct_rates()
ds = column.to_xarray()
ds['O2'].sel(x=5.0, method='nearest').plot()
df = column.to_dataframe('O2', x=[2.0, 5.0], time=1.0)
# Columns: time, x, species, value. x and time hold the selected grid nodes.
```

Install xarray with `pip install "porousmedialab[export]"` or `pip install xarray`.

## Development Commands (Makefile)

The project includes a Makefile for common tasks:

```bash
make install       # Install dependencies
make test          # Run test suite
make benchmark     # Run performance optimization benchmark
make benchmark-ode # Run ODE solver benchmark
make build         # Build package
make release       # Show GitHub Release publishing instructions
make clean         # Clean build artifacts
```

## Publishing a Release

Set up a [PyPI Trusted Publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) for the existing `porousmedialab` project once with these GitHub Actions settings.

| PyPI field | Value |
|---|---|
| Owner | `biogeochemistry` |
| Repository name | `PorousMediaLab` |
| Workflow name | `publish.yml` |
| Environment name | `pypi` |

In GitHub, create the `pypi` environment and select **Selected branches and tags** under **Deployment branches and tags**. Add a **Tag** rule with the pattern `v*`.

After CI passes on the release commit on `master`, publish a GitHub Release with a matching version tag such as `v4.0.0`. Set the GitHub pre-release flag for pre-release versions such as `v4.1.0rc1`. The workflow builds the distributions, smoke-tests the installed wheel, and uploads the distributions to PyPI using OIDC.

# Manual installation

- Install Python version 3.10 or higher ([click](https://www.python.org/downloads/));
- Download and unzip or clone (using git) this repository (PorousMediaLab);
- Open terminal and go to the PorousMediaLab folder using ```cd``` command. If you have problems with the terminal, check this [guide](https://www.davidbaumgold.com/tutorials/command-line/);
- Install dependencies: ```pip install numpy numexpr scipy matplotlib seaborn h5py jupyter```
- In terminal run command ```jupyter notebook```;
- You will see the folders of the PorousMediaLab project; you can go in "examples" folder and play with them.

# Testing

To run the test suite:

```bash
pip install pytest pytest-cov pyyaml
pytest tests/ -v
```

For coverage report:

```bash
pytest tests/ --cov=porousmedialab --cov-report=term-missing
```

# Citation

Igor Markelov (2020). Modelling Biogeochemical Cycles Across Scales: From Whole-Lake Phosphorus Dynamics to Microbial Reaction Systems. UWSpace. http://hdl.handle.net/10012/15513

# Contribution

I am looking for contributors specifically for incorporation of:

- sensitivity tests
- coupling unsaturated flow to transport ([#82](https://github.com/biogeochemistry/PorousMediaLab/issues/82))
- thermodynamic calculations
- your crazy ideas and needs

If you wish to contribute in this open source project, please, create pull request or contact me via email: is.markelov@gmail.com. 

# Acknowledgements

This project was funded by 

- Lakes in Transition (Research Council of Norway project no. 244558/E50 (https://prosjektbanken.forskningsradet.no/#/project/NFR/244558)

- the Canada Excellence Research Chair in Ecohydrology (https://www.cerc.gc.ca/chairholders-titulaires/former-ancien-eng.aspx).


# MIT License

Copyright (c) 2019 Igor Markelov

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
