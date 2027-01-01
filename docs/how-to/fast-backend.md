# Compiled Reaction Backend (`[fast]`)

Accelerate stiff multi-species reaction networks and monolithic columns using the optional Numba compiled backend.

## Installation and activation

Install the `[fast]` extra:

```bash
pip install "porousmedialab[fast]"
```

Enable the compiled backend on any `Batch` or `Column` using `ode_method='batched_stiff'`:

```python
from porousmedialab import Column, reaction_backend

column = Column(
    length=20.0, dx=0.2, tend=1.0, dt=0.01,
    ode_method="batched_stiff",
    reaction_backend="compiled",
    reaction_threads=1,
)
# ... register species, constants, and reactions ...

# Warm the on-disk Numba cache before timed loops
reaction_backend.prepare(column)
column.solve(verbose=False)
```

## Cache warming and recompilation behavior

- The first compiled run for a new reaction topology can take tens of seconds while LLVM compiles the specialized ROS3/Rodas3 driver and static sparse LU kernel; subsequent runs reuse the on-disk Numba cache.
- Call `porousmedialab.reaction_backend.prepare(model)` before timing a benchmark or driver loop.
- Updating constants (`set_constants`), diffusivities (`update_diffusion`), boundary values (`set_boundary`), per-species `atol`, or `Reservoir` parameters (`height`, `conc`, `source`, or the active reservoir set) triggers **zero recompilations**.

## Sparse LU with automatic dense fallback

For supported reaction topologies, the compiled ROS3 backend solves the stage linear systems using a static sparse LU factorization. Every one of these solves is checked; if a check fails, that attempt is recomputed at the same step size with dense partial-pivoting LU. The curvature test of ROS3 (see [solvers](../science/solvers.md)) can need one more solve with the same factors. This solve has no such check, because its result only decides whether the step is retried with a smaller size. If its result is not finite, the test does not reject the step.

In `model.reaction_solver_stats`:

- `backend_calls` counts completed compiled reaction calls.
- `last_backend` records `'compiled'`, `'numpy'`, or `None`.
- `last_backend_fallback` records the reason when the compiled backend was bypassed.
- `lu_node_factors` counts factorizations across both passes; in models without clamped rates, when all stage matrices have finite row sums, `lu_node_factors - node_attempts` gives the number of dense fallback recomputations.

If the solution in a cell stays on the threshold of a switch, NumPy solves the call for this cell. The compiled code makes the first pass over the call. If this pass fails, NumPy repeats the call with the mixed rates (see [solvers](../science/solvers.md)). `last_backend` stays `'compiled'`, no warning appears, and `node_repeated` counts the repeat. Such a cell costs about as much time as with `reaction_backend='numpy'`. The other cells keep the speed of the compiled code. For such a call, `lu_node_factors - node_attempts` does not give the number of dense recomputations.

When an operator-split reaction call cannot use the compiled backend (for example if Numba is not installed or an unsupported expression appears), the solver tries NumPy ROS3 and emits `ReactionBackendWarning` (a subclass of `ReactionFallbackWarning`, importable from `porousmedialab.desolver`) once per program classification. Under `coupling='monolithic'`, there is no silent fallback.

## Threading and multiprocessing

Set `reaction_threads > 1` on operator-split runs to parallelize ROS3 solves across grid nodes (or `Batch` cells). The default `reaction_threads=1` uses the serial dispatcher and leaves Numba's thread pool uninitialized. Under `coupling='monolithic'`, `reaction_threads` must remain `1`.

If your application uses Python `multiprocessing` after running a threaded dispatcher or while compiling a kernel, use the `spawn` or `forkserver` start method; `fork` requires a quiescent parent process with no active Numba compilation or thread pool.
