# Performance Guide

PorousMediaLab exposes several solver, grid, and compilation choices that determine wall-clock runtime for stiff 1D reactive transport models.

## Choosing a reaction solver (`ode_method`)

| Method | Best suited for | Notes |
| --- | --- | --- |
| `'scipy'` (default) | Small to medium networks, fine grids with few species | Vectorized `scipy.integrate.solve_ivp` with block-diagonal Jacobian sparsity (`LSODA`, `BDF`, `Radau`, `RK45`, `RK23`, `DOP853`). |
| `'batched_stiff'` | Stiff multi-species networks across many nodes or multi-cell `Batch(N=...)` | Adaptive 3rd-order Rosenbrock (ROS3) with an analytical Jacobian; supports `reaction_backend='compiled'` and `ph_coupling='implicit'`. |
| `'scipy_sequential'` | Legacy per-node LSODA when independent node step control is needed without ROS3 | Supports `'LSODA'` only; slower than `'scipy'` or `'batched_stiff'` on large grids. |
| `'rk4'`, `'butcher5'` | Non-stiff kinetics with small fixed `dt` in which no species runs out | Fixed-step numexpr evaluators; control threads with `numexpr_threads`. Otherwise use `'batched_stiff'`. |

## Compiled reaction backend (`[fast]`)

For stiff networks on `ode_method='batched_stiff'` or `coupling='monolithic'`, installing `porousmedialab[fast]` and setting `reaction_backend='compiled'` compiles the ROS3/Rodas3 driver and static sparse LU solver with Numba:

1. Warm the on-disk Numba cache once with `reaction_backend.prepare(model)` before timed loops.
2. Updating constants, diffusivities, boundary values, or `Reservoir` parameters between steps causes zero recompilations.
3. For operator-split runs with many nodes, set `reaction_threads > 1` to parallelize across nodes (monolithic runs require `reaction_threads=1`).

See {doc}`how-to/fast-backend` for fallback diagnostics and multiprocessing start-method rules.

## Grid design and stretched meshes

Steep biogeochemical gradients (such as the sediment-water interface oxic layer) require fine spacing near $x = 0$, not throughout the entire core. Use `stretched_grid()` with `Column.from_grid()` to concentrate nodes near the interface while keeping the total node count $N$ compact. Start with `growth <= 1.15` and verify convergence of boundary fluxes and profiles. See {doc}`how-to/grids-and-units`.

## Monolithic vs. operator-split coupling

- Operator splitting (`coupling='operator_split'`) factors one tridiagonal transport system per species and solves node-local reaction ODEs independently. It is fast when the outer step `dt` resolves boundary-layer depletion.
- Monolithic coupling (`coupling='monolithic'`) solves a coupled block-tridiagonal Rodas3 system over all nodes and species simultaneously (with a sparse Schur complement for `Reservoir` boundaries). Each step costs more than an operator-split step of the same `dt`, but removes splitting error so larger outer steps often reach the same boundary-flux accuracy.

## Streaming mode memory footprint

In history mode (`streaming=False`), every species allocates an `(N, T)` array for all output times. Long multi-year simulations with fine `dt` should use `streaming=True` and call `step(dt)`, keeping only a two-slot rolling buffer and recording summaries externally. See {doc}`how-to/streaming-and-checkpoints`.

## Running the benchmark suite

From a development checkout:

```bash
make benchmark          # Transport and full-column benchmarks
make benchmark-ode      # Reaction ODE solver comparison
```

Additional focused benchmark scripts live under `benchmarks/` (`benchmark_acid_base.py`, `benchmark_batched_reactions.py`, `benchmark_monolithic_reservoir.py`).
