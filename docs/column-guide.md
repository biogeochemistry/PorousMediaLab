---
orphan: true
---

# Column Guide (Moved)

The Column Guide has been reorganized into focused topic pages under {doc}`how-to/index`:

- {doc}`how-to/species-and-reactions`: creating a `Column`, adding dissolved/solid/immobile species, `add_reaction`, and reaction solvers.
- {doc}`how-to/boundaries-and-schedules`: `Fixed`, `Flux`, `TotalFlux`, `NoFlux`, schedules, bioirrigation, and depth-dependent diffusion.
- {doc}`how-to/grids-and-units`: `Column.from_grid`, `stretched_grid`, declaring `units`, and `convert()`.
- {doc}`how-to/acid-base-and-ph`: Henry partitioning, transported totals, and implicit pH coupling.
- {doc}`how-to/streaming-and-checkpoints`: `streaming=True`, `step(dt)`, `StepReport`, checkpoints, and CSV restarts.
- {doc}`how-to/monolithic-and-reservoir`: `coupling='monolithic'` and finite overlying `Reservoir` boundaries.
- {doc}`how-to/fast-backend`: optional Numba compiled reaction backend (`[fast]`).
- {doc}`how-to/plotting` and {doc}`how-to/export`: plotting, `to_xarray()`, `to_dataframe()`, and HDF5 export.
- {doc}`how-to/checks-and-mass-balance`: `check()`, `mass_balance()`, `negative_policy`, and flux estimation.
- {doc}`how-to/richards`: coupling `ColumnWaterFlow` from `RichardsModel`.
- {doc}`science/conventions`: canonical coordinate, phase, and flux sign conventions.
