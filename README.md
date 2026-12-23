[![PyPI version](https://img.shields.io/pypi/v/porousmedialab.svg)](https://pypi.org/project/porousmedialab/)
[![Python versions](https://img.shields.io/pypi/pyversions/porousmedialab.svg)](https://pypi.org/project/porousmedialab/)
[![Tests](https://github.com/biogeochemistry/PorousMediaLab/actions/workflows/tests.yml/badge.svg)](https://github.com/biogeochemistry/PorousMediaLab/actions/workflows/tests.yml)
[![Docs](https://github.com/biogeochemistry/PorousMediaLab/actions/workflows/docs.yml/badge.svg)](https://biogeochemistry.github.io/PorousMediaLab/)
[![DOI](https://zenodo.org/badge/78385496.svg)](https://zenodo.org/badge/latestdoi/78385496)
[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://github.com/biogeochemistry/PorousMediaLab/blob/master/LICENSE)

# PorousMediaLab

Batch and 1D reactive transport modelling of sediments, soils, and aquifers in Python. Define reaction networks and stoichiometry as readable expressions, then run operator-split or monolithic coupled transport-reaction-pH simulations on uniform or stretched grids with finite overlying reservoirs and closed discrete mass balances.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/biogeochemistry/PorousMediaLab/master/docs/_static/readme/hero-dark.png">
  <img alt="Sediment column under a finite reservoir: pore-water O2 depth-time heatmap, final redox profiles, bottom-water reservoir O2 and SWI uptake" src="https://raw.githubusercontent.com/biogeochemistry/PorousMediaLab/master/docs/_static/readme/hero-light.png">
</picture>

## Capabilities

- **Batch and 1D columns:** `Batch` reactors and `Column` / `Column.from_grid` models with uniform or `stretched_grid` meshes and depth-varying porosity.
- **Readable kinetics and stoichiometry:** `add_reaction` with `kinetics.monod` / `kinetics.inhibition`, cross-phase scaling (`per='solid'`, `per='aqueous'`), and pre-run expression validation.
- **Acid-base speciation and implicit pH:** equilibria on transported totals (`add_acid`, `add_background_charge`), Henry partitioning, and `ph_coupling='implicit'` inside stiff solvers.
- **Monolithic and operator-split solvers:** simultaneous transport-reaction-pH integration (`coupling='monolithic'`) or operator splitting with adaptive `batched_stiff` Rosenbrock solvers.
- **Conservative boundaries and reservoirs:** `Fixed`, `Flux`, `TotalFlux`, `NoFlux`, finite well-mixed `Reservoir` top boxes, piecewise schedules, and nonlocal exchange.
- **Unsaturated flow:** 1D Richards equation (`RichardsModel`) with conservative water-flow coupling to `Column`.
- **Verification and export:** pre-run `check()`, exact discrete `mass_balance()` ledgers, declared `units` with `convert()`, `step()` / `get_state()` checkpoints, and `to_xarray()`, `to_dataframe()`, and HDF5 export.
- **Parameter calibration:** `Calibrator` with weighted least squares, parameter uncertainty, and local sensitivity analysis.

## Installation

PorousMediaLab supports Python 3.11 to 3.13.

| Install target | Command | Includes |
| --- | --- | --- |
| Core | `pip install porousmedialab` | NumPy, SciPy, numexpr, Matplotlib, Seaborn, h5py |
| Compiled reactions | `pip install "porousmedialab[fast]"` | Optional Numba backend for `batched_stiff` and monolithic runs |
| Scientific export | `pip install "porousmedialab[export]"` | Optional `xarray` support for `to_xarray()` |
| Development | `poetry install --with notebooks` | Test suite, coverage, and Jupyter notebooks (Python 3.11.5 or later) |

## Quickstarts

### 1. Batch redox network with mass-balance check

```python
from porousmedialab import Batch
from porousmedialab.kinetics import inhibition, monod

batch = Batch(tend=40, dt=1, units=dict(time="d", concentration="mmol/L"))
batch.add_species("OM", 12.0)
batch.add_species("O2", 0.25)
batch.add_species("NO3", 1.5)
batch.add_species("CO2", 2.0)
batch.constants.update(k=0.12, Km_O2=0.01, Km_NO3=0.02)
batch.add_reaction("aerobic", "OM + O2 -> CO2", "k * OM * " + monod("O2", "Km_O2"))
batch.add_reaction(
    "denit",
    "OM + 4/5 NO3 -> CO2",
    "k * OM * " + monod("NO3", "Km_NO3") + " * " + inhibition("O2", "Km_O2"),
)
batch.solve(verbose=False)
assert batch.mass_balance().closes(1e-10)
```

### 2. 1D sediment column on a stretched grid

```python
from porousmedialab import Column, Fixed, TotalFlux, stretched_grid
from porousmedialab.kinetics import inhibition, monod

x = stretched_grid(20.0, 0.1, 1.5, 1.15, uniform_depth=1.0)
col = Column.from_grid(
    x, tend=0.4, dt=0.01, w=0.2, porosity=0.85,
    ode_method="batched_stiff",
    units=dict(length="cm", time="yr", concentration="mmol/L"),
)
col.add_species("O2", D=368.0, init_conc=0.0, top=Fixed(0.25))
col.add_species("NO3", D=350.0, init_conc=0.0, top=Fixed(0.05))
col.add_species("OM", D=15.0, init_conc=15.0, phase="solid", top=TotalFlux(180.0))
col.constants.update(k=1.5, Km_O2=0.02, Km_NO3=0.005)
col.add_reaction("ox", "OM + O2 ->", "k * OM * " + monod("O2", "Km_O2"), per="solid")
col.add_reaction(
    "denit",
    "OM + 4/5 NO3 ->",
    "k * OM * " + monod("NO3", "Km_NO3") + " * " + inhibition("O2", "Km_O2"),
    per="solid",
)
col.solve(verbose=False)
assert col.mass_balance().closes(1e-10)
```

### 3. Monolithic solver with a finite overlying reservoir

```python
import numpy as np
from porousmedialab import Column, NoFlux, Reservoir, TotalFlux, stretched_grid
from porousmedialab.kinetics import monod

x = stretched_grid(15.0, 0.08, 0.9, 1.12, uniform_depth=0.8)
col = Column.from_grid(
    x, tend=30.0, dt=2.0, w=5.5e-4,
    porosity=lambda z: 0.75 + 0.15 * np.exp(-0.25 * z),
    streaming=True, ode_method="batched_stiff", coupling="monolithic",
    units=dict(length="cm", time="d", concentration="mmol/L"),
)
col.add_species("O2", D=1.01, init_conc=0.28 * np.exp(-x / 1.5),
                top=Reservoir(height=60.0, conc=0.28), bottom=NoFlux())
col.add_species("OM", D=0.041, init_conc=18.0, phase="solid",
                top=TotalFlux(0.40), bottom=NoFlux())
col.constants.update(k=0.0045, Km_O2=0.02)
col.add_reaction("aerobic", "OM + O2 ->", "k * OM * " + monod("O2", "Km_O2"), per="solid")

for _ in range(15):
    rep = col.step(2.0)

o2_bottom_water = rep.reservoir_top["O2"]
swi_uptake = -rep.top_flux["O2"] / rep.dt  # positive into sediment
assert col.mass_balance().closes(1e-10)
```

> **Compiled reaction backend (`[fast]`):** Install `porousmedialab[fast]` and pass `reaction_backend="compiled"` with `ode_method="batched_stiff"` (and optionally `reaction_threads > 1` for operator-split runs). Call `reaction_backend.prepare(model)` once before timing to warm the on-disk Numba cache; when Numba is absent or unsupported, operator-split runs fall back to NumPy ROS3 with a warning and report the active engine in `model.reaction_solver_stats`.

## Documentation and examples

- [Documentation site](https://biogeochemistry.github.io/PorousMediaLab/): quickstart, batch, column, Richards flow, and calibration guides.
- [Example gallery](https://biogeochemistry.github.io/PorousMediaLab/gallery/index.html): executed examples with downloadable scripts and notebooks.
- [Examples index](https://github.com/biogeochemistry/PorousMediaLab/blob/master/examples/README.md): gallery scripts, how to run them, and where each former notebook went.
- [Changelog](https://github.com/biogeochemistry/PorousMediaLab/blob/master/CHANGELOG.md): release history and migration notes.

## Citation

If you use PorousMediaLab in published work, cite the thesis and software release (machine-readable metadata in [CITATION.cff](https://github.com/biogeochemistry/PorousMediaLab/blob/master/CITATION.cff)):

- Igor Markelov (2020). *Modelling Biogeochemical Cycles Across Scales: From Whole-Lake Phosphorus Dynamics to Microbial Reaction Systems*. University of Waterloo, UWSpace: http://hdl.handle.net/10012/15513
- Software archive on Zenodo: https://zenodo.org/badge/latestdoi/78385496

## Acknowledgements

This project was funded by Lakes in Transition (Research Council of Norway, project no. [244558/E50](https://prosjektbanken.forskningsradet.no/#/project/NFR/244558)) and the [Canada Excellence Research Chair in Ecohydrology](https://www.cerc.gc.ca/chairholders-titulaires/former-ancien-eng.aspx).

## Contributing and license

Development setup, testing, Makefile targets, and release instructions live in [CONTRIBUTING.md](https://github.com/biogeochemistry/PorousMediaLab/blob/master/CONTRIBUTING.md). PorousMediaLab is released under the [MIT License](https://github.com/biogeochemistry/PorousMediaLab/blob/master/LICENSE).
