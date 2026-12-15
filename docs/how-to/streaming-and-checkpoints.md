# Streaming Mode, Checkpoints, and Restarts

Drive a `Batch` or `Column` one step at a time with `streaming=True`, inspect exact per-step `StepReport` ledgers, implement checkpoint/retry loops with `get_state()` and `set_state()`, and save or load CSV restart profiles.

## Driving a model with `streaming=True`

Choose `streaming=True` when coupling PorousMediaLab to an external driver, adapting outer step widths dynamically, or running long simulations without storing full `(N, T)` arrays in memory.

### Streaming Column with checkpoint and retry

```python
import numpy as np
from porousmedialab import Column, Fixed

column = Column(length=4, dx=0.1, tend=1, dt=0.01, streaming=True, porosity=0.8)
column.add_species("A", D=0.02 + 0.01 * column.x, init_conc=1, top=Fixed(1))
column.set_boundary("A", top=Fixed(1.2))

checkpoint = column.get_state()
reports = [column.step(0.01)]
if reports[0].top_flux["A"] < -0.0082:
    column.set_state(checkpoint)
    reports = [column.step(0.005), column.step(0.005)]

column.update_diffusion("A", np.full(column.N, 0.03))
```

### Streaming Batch

```python
from porousmedialab import Batch

batch = Batch(tend=1, dt=0.01, N=3, streaming=True)
batch.add_species("A", [1.0, 2.0, 3.0])
batch.constants["k"] = 0.1
batch.dcdt["A"] = "-k * A"

batch.set_constants(k=[0.1, 0.2, 0.3])
batch.set_state({"A": [1.5, 2.0, 2.5]})
checkpoint = batch.get_state()
report = batch.step(0.02)
updated_profiles = batch.state
batch.set_state(checkpoint)
```

In streaming mode, `tend` is metadata and the constructor's `dt` is the nominal width. Each `step(dt)` commits a positive finite time width and advances `current_time` and `step_index`. All five reaction solvers support streaming.

## Reading `StepReport`

Each committed `step(dt)` returns a frozen `StepReport` with read-only mappings over physical species:

- **Column:** `inventory_start`, `inventory_end`, `top_flux`, `top_advective`, `bottom_flux`, `bottom_advective`, `nonlocal_`, `reaction_amounts`, `clamp_amounts`, `henry_amounts`, `acid_base_amounts` (all in concentration times length per bulk area, **outward positive** at both boundaries). Diffusive exchange (including Dirichlet re-pins) is `top_flux - top_advective` and `bottom_flux - bottom_advective`.
- **Batch:** inventories and reaction, clamp, Henry, and acid-base amounts are read-only length-`N` arrays in concentration units; boundary and nonlocal fluxes are zero.
- **Monolithic and Reservoir extras:** `rate_amounts`, `monolithic_solver_stats`, `reservoir_top`, and `reservoir_delta` (see {doc}`monolithic-and-reservoir`).

For every Column species, the discrete step balance closes to roundoff:

$$\Delta I = I_{\text{end}} - I_{\text{start}} = -\text{top\_flux} - \text{bottom\_flux} - \text{nonlocal\_} + \text{reaction\_amounts} + \text{clamp\_amounts} + \text{henry\_amounts} + \text{acid\_base\_amounts}$$

## Checkpoints (`StepState`) and profile imports

- `get_state()` captures a `StepState` snapshot of profiles, clock, equilibrium bindings, telemetry, and (for monolithic reservoir columns) pending reservoir resets. Capture it after configuring inputs for the upcoming step.
- `set_state(checkpoint)` restores exact replay state on a compatible streaming model (same grid, constructor route, coupling mode, and package version).
- `model.state` returns independent copies of the live physical profiles. `set_state(mapping)` imports new profile vectors (refreshing warm chemistry diagnostics) without resetting the clock.
- A failed `step()` automatically rolls back to the last committed state.
- `reset()` restores the initial setup seeds and permits structural model edits (adding species, rates, or phase declarations).

Each transported species caches up to 8 LU factorizations keyed by `(dt, boundary_kinds)`. Changing boundary values reuses factors; changing `theta`, `density`, `w`, or `D` retires affected factors.

Note that `solve()`, `integrate_one_timestep()`, `reconstruct_rates()`, `to_xarray()`, `to_dataframe()`, `save_results_in_hdf5()`, and `ColumnWaterFlow` require history mode (`streaming=False`). In streaming mode, read `column.state`, `inventory(..., -1)`, `boundary_flux(..., -1)`, `nonlocal_exchange(..., -1)`, and collect `StepReport` data in your driver.

## Saving and loading CSV restart profiles

For simple warm-start restarts across scripts:

```python
column.save_final_profiles(directory="restart_profiles")
```

Load those CSV files back as initial conditions on a matching column:

```python
column.load_initial_conditions(directory="restart_profiles")
```
