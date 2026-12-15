---
orphan: true
---

# Batch Guide (Moved)

The Batch Guide has been reorganized into focused topic pages under {doc}`how-to/index`:

- {doc}`how-to/species-and-reactions`: creating a `Batch`, multi-cell `Batch(N=...)`, species, `add_reaction`, constants, and reaction solvers.
- {doc}`how-to/grids-and-units`: declaring `units` and converting inputs with `convert()`.
- {doc}`how-to/acid-base-and-ph`: Henry partitioning, acid-base speciation, transported totals, and implicit pH coupling.
- {doc}`how-to/streaming-and-checkpoints`: `streaming=True`, `step(dt)`, `StepReport`, and `get_state()` / `set_state()`.
- {doc}`how-to/fast-backend`: optional Numba compiled reaction backend (`[fast]`).
- {doc}`how-to/plotting` and {doc}`how-to/export`: plotting, `to_xarray()`, `to_dataframe()`, and HDF5 export.
- {doc}`how-to/checks-and-mass-balance`: `check()`, `mass_balance()`, `negative_policy`, and `clamp_count`.
- {doc}`how-to/calibration`: fitting parameters with `Calibrator`.
