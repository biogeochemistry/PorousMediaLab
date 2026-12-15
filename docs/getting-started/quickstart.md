# Quickstart

Three minimal, self-contained simulations that each run in under a second on the NumPy backend and check exact discrete mass conservation.

## 1. Batch redox network with mass-balance check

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

## 2. 1D sediment column on a stretched grid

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

## 3. Monolithic solver with a finite overlying reservoir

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

```{note}
**Compiled reaction backend (`[fast]`):** Install `porousmedialab[fast]` and pass `reaction_backend="compiled"` with `ode_method="batched_stiff"` (and optionally `reaction_threads > 1` for operator-split runs). Call `reaction_backend.prepare(model)` once before timing to warm the on-disk Numba cache; when Numba is absent or unsupported, operator-split runs fall back to NumPy ROS3 with a warning and report the active engine in `model.reaction_solver_stats`. See {doc}`../how-to/fast-backend`.
```

## Key concepts

| Concept | Description |
| --- | --- |
| `species` | Chemical compounds and state variables tracked by the model |
| `constants` | Scalar or per-node parameters referenced in rate expressions |
| `rates` | Mathematical string expressions for reaction rates |
| `dcdt` | Time derivative expression for each species (or derived via `add_reaction`) |
| `profiles` | Current concentration array at each grid node |
| `mass_balance()` | Exact discrete inventory and flux closure report over committed steps |

## Next steps

- Follow the {doc}`../tutorials/batch-roden` or {doc}`../tutorials/sediment-column` tutorial.
- Review coordinate and flux sign rules in {doc}`../science/conventions`.
- Browse task-specific recipes in {doc}`../how-to/index`.
