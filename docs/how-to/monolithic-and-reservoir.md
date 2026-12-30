# Monolithic Solver and Overlying Reservoirs

Integrate transport, kinetic reactions, implicit pH, and finite well-mixed overlying water reservoirs simultaneously in a single L-stable Rodas3 step using `coupling='monolithic'` and `Reservoir`.

## Monolithic coupled transport-reaction-pH solver

By default, `Column` uses operator splitting (`coupling='operator_split'`). When fast reactions deplete a solute within a thin boundary layer during a single outer step, operator splitting can under-predict boundary fluxes unless the outer step is subdivided. Pass `coupling='monolithic'` to integrate all processes simultaneously with an adaptive 3rd-order L-stable Rodas3 solver inside each `step()`:

```python
from porousmedialab import Column, Fixed, NoFlux, reaction_backend

column = Column.from_grid(
    x, tend=1.0, dt=1 / 365,
    streaming=True,
    ode_method="batched_stiff",
    ph_coupling="implicit",
    coupling="monolithic",
    reaction_backend="compiled",  # or "numpy"
    rtol=1e-4, atol=1e-8,
    max_step=None,                # optional sub-step cap in model time units
)
```

### Requirements and behavior

- Requires `streaming=True`, `ode_method='batched_stiff'`, and `reaction_threads=1`. If an acid-base system is registered, `ph_coupling='implicit'` is required.
- Henry/partition equilibria, `ColumnWaterFlow`, and time-varying callable or table boundary/exchange values that change within a single step are rejected with `ValueError`. Piecewise-constant schedules resolve per step, and calling `set_boundary()` between steps is supported.
- `coupling` is read-only after construction. `max_step` (`None` or a positive finite float) can be updated between steps. `splitting` and `time_weight` are ignored (`check()` notes this).
- There is **no silent fallback** to operator splitting or another backend. Failures (`attempt_limit`, `underflow`, `nonfinite`, `ph_root`) raise `MonolithicSolverError` (a subclass of `NumericalInstabilityError`) and leave the model at its pre-step state. There is one exception: in a model with reacting `'clip'` or `'raise'` species or with clamped rates that the solver checks, the same solver first repeats the failed column step with fewer or without checks, and it raises only if this fails too. The first repeat that succeeds gives a `RuntimeWarning` ([details](checks-and-mass-balance.md)).
- **Positivity policy:** Under `negative_policy='raise'`, each species receives a positivity floor fixed from its opening state $\min(-\min(\text{negative\_tol}, 10\,\text{atol}), \min(0, \min_n C_0))$. Setting `negative_tol=0.0` disables the in-step guard while still checking at commit; prefer `negative_tol=None` (default) or positive `negative_tol`. Events are counted in `MonolithicSolverStats.negative_policy_events`. Under `negative_policy='clip'`, the solver can retry a step in which a species runs out. Under both policies, it can retry a step in which a species near zero would lose its supply or send it to the wrong product, or grow by itself from below its `atol` ([details](checks-and-mass-balance.md)).
- **Ledgers and statistics:** Each `StepReport` populates exact discrete boundary fluxes, `nonlocal_`, `reaction_amounts`, `clamp_amounts`, per-reaction bulk amounts `rate_amounts` (weighted by carrier capacity), and per-step `monolithic_solver_stats` (`MonolithicSolverStats`). Cumulative stats live on `column.monolithic_solver_stats` and are stored in `StepState` checkpoints (which carry a `'monolithic'` schema marker).
- **Zero recompilation:** Call `reaction_backend.prepare(column)` once before stepping. Updating diffusion, constants, or boundary values between steps triggers zero Numba recompilations.

### Fail on a repeated step

Check the report after each step if your application requires all solver
checks to pass, even when the model has already warned about an earlier
repeat with fewer checks, an unresolved crossing, or an unresolved cycle.

```python
stats = column.step(dt).monolithic_solver_stats
if stats.failed_solves or stats.unresolved_crossings or stats.unresolved_cycles:
    raise RuntimeError("The monolithic step used fewer checks or left an unresolved crossing or cycle")
```

The check runs after the step commits. To discard that step, save a checkpoint
before calling `step()` and restore it with `set_state()` before raising.

### Fast rates that hold a species at a threshold

A fast clamped rate such as `k * where(Ca > K, Ca - K, 0)` keeps `Ca` close to `K`, for example at a mineral in equilibrium. The solver can then cross the threshold in every internal step. Each step stays inside the tolerance, but the errors can add up. `coupling='monolithic'` notices this: if a rate switches more than 10 times in a row close to its threshold, the column step is solved again from its start with smaller tolerances. You do not have to set anything.

The counters of the step show what happened:

```python
s = column.step(dt).monolithic_solver_stats
s.discarded_solves    # solves that were thrown away; above 0 if the step was repeated
s.unresolved_cycles   # 1 if the repeats did not settle it and the result can be wrong
```

The solver tries up to four levels with smaller tolerances. If none finishes, it runs the original solve and warns once per model if that solve finishes. This pays for the smaller-tolerance attempts as well as the original solve. Follow the warning's advice to increase `ode_max_substeps` or use smaller `rtol` and `atol`. If the step stops with `attempt_limit`, try increasing `ode_max_substeps`, for example tenfold.

The solver recognizes forms such as `where(Ca > K, Ca - K, 0)`, `where(Ca > K, Ca / K - 1, 0)`, and `where(Ca + Km > 0, Ca + Km, 0)` with a negative `Km`. In these forms, the nonzero branch is a scaled difference of the terms being compared. Some factors can prevent recognition even when their sign is known, for example `exp(Ca - K)` multiplying `Ca / K - 1` inside the branch. The difference and the ratio are different rate laws, so keep the form that your rate constant belongs to. The solver also recognizes a minus sign inside `where()` and a power of the difference from 1 to below 2, also with a named exponent. Each clamp in a product can have its own crossing check. A named exponent can prevent this if the solver recognizes both factors as clamps. The check can miss all other forms, even if they are 0 at the threshold: `1 - K / Ca`, `log(Ca / K)`, `(Ca / K)**1.5 - 1`, powers below 1 or at least 2, `(Ca > K) * (Ca - K)`, conditions with `&` or `|`, jumps, and factors of unknown sign such as `1 - phi` inside `where()`. The automatic clamp of `non_negative_rates=True` does not cover all of these cases. Compare a model with such a rate with a run at `rtol=1e-5` and `atol=1e-8`.

We tested this with 700 random columns with diffusion: one mineral that only precipitates, 21 nodes, `k * dt` from 10 to 1e8, three column steps, and an independent stiff integration as the reference. "Wrong" means more than 5 times the tolerance `1e-6 + 1e-3 * M` at some node.

| Setting | Finished | Wrong | Largest error, in tolerances |
|---|---|---|---|
| 4.36.0, default | 514 | 69 | 163 |
| With the repeat, default | 700 | 1, with the warning | 8.6 |
| With the repeat, `rtol=1e-5`, `atol=1e-8` | 699 | 0 | 0.009 |

With `ode_max_substeps=40960` the one wrong column finished without a warning and was right.

**Flux through a boundary with a fixed concentration.** The repeat does not help where the solver takes few, long steps. The amount that leaves through the top can then be far off in relative terms if it is small compared with `rtol` times the concentration. In 503 columns with a fixed concentration at the top it was wrong in 23. If you need this flux, repeat the run with `rtol=1e-5` and `atol=1e-8` and compare.

## Finite well-mixed top reservoir (`Reservoir`)

Under `coupling='monolithic'`, aqueous transported species can couple their top boundary to a finite well-mixed overlying water box of effective height $H = V_{\text{contact}} / A_{\text{sed}}$ (in model length units) and optional constant external source $S$ (amount per bulk area per model time; negative values allowed):

```python
from porousmedialab import Column, NoFlux, Reservoir

column.add_species(
    "O2", D=120.0, init_conc=0.1, phase="aqueous",
    top=Reservoir(height=377.89, conc=0.112, source=0.0),
    bottom=NoFlux(),
)

# Update between steps (height, one-shot reset conc, source):
column.set_boundary("O2", top=Reservoir(377.89, conc=0.108, source=0.0))
```

### Governing balance and discretization

With inward-to-sediment flux $J_{\text{top}}$ and nonlocal flux $J_{\text{irr}}$:

$$H \frac{\mathrm{d}C_{\text{top}}}{\mathrm{d}t} = -J_{\text{top}} - J_{\text{irr}} + S$$

On a vertex-centred grid, node 0 has half control volume $V_0$ and capacity $m_0 = V_0 \kappa_0$. Continuity $C_0 = C_{\text{top}}$ lumps the reservoir and node-0 half cell into a single unknown $z = C_{\text{top}} = C_0$ with combined capacity $H + m_0$, solved implicitly inside the same Rodas3 and implicit-pH step via a structured sparse Schur complement. As $H \to \infty$, trajectories and `top_flux` converge to `Fixed(C0)` at $O(1/H)$.

### Update semantics

- **One-shot `conc` reset vs. continuity:** `Reservoir(H, conc=C0, source=S)` updates $H$ and $S$ and schedules a one-shot reset to $C_0$ at the start of the next `step()`, conservatively equilibrating node 0 without creating mass:

  $$\Delta_{\text{bw}} = \frac{m_0 (C_{0,\text{old}} - C_0)}{H + m_0}, \qquad C_{\text{eq}} = C_0 + \Delta_{\text{bw}}$$

  Passing `conc=None` updates $H$ and $S$ while keeping the evolved $C_{\text{top}}$ continuous. Passing a plain number `set_boundary(name, top=v)` on an active reservoir keeps $H$ and $S$ and schedules a reset to `float(v)`. Switching to `Fixed`, `Flux`, `TotalFlux`, or `NoFlux` exits reservoir mode and clears pending resets.

### Discrete conservation identities

When at least one reservoir is attached, `StepReport.reservoir_top` and `StepReport.reservoir_delta` return read-only mappings in registration order (`None` when no reservoir is attached). `reservoir_delta` is accumulated directly as $H(\Delta_{\text{bw}} + \sum \Delta z)$ to prevent catastrophic cancellation at large $H$. With outward-positive `top_flux`, `bottom_flux`, and `nonlocal_`:

- **Sediment** (`mass_balance()` closes unchanged):

  $$\Delta I_{\text{sed}} = -\text{top\_flux} - \text{bottom\_flux} - \text{nonlocal\_} + \text{reaction\_amounts} + \text{clamp\_amounts}$$

- **Reservoir:**

  $$\text{reservoir\_delta} = \text{top\_flux} + \text{nonlocal\_} + S\,\Delta t$$

- **Combined:**

  $$\Delta I_{\text{sed}} + \text{reservoir\_delta} = S\,\Delta t - \text{bottom\_flux} + \text{reaction\_amounts} + \text{clamp\_amounts}$$

### Positivity, scope, and checkpoints

- **Positivity and uptake bound:** Node 0 is never clipped under `'clip'`, so the reservoir identity closes exactly and benthic uptake obeys $-(\text{top\_flux} + \text{nonlocal\_}) \le H (C_{\text{top,start}} + \text{atol}) + S\,\Delta t$. A negative source $S < 0$ that drains the reservoir below its floor raises `MonolithicSolverError('underflow')` and rolls back the step.
- **Scope:** Top boundary only, `coupling='monolithic'` only, aqueous transported solutes only, and `c0='top'` when nonlocal exchange is attached. Legacy `bc_top_type='reservoir'`, tuples, and schedules raise `ValueError`. Free gases sharing pore-water porosity (such as ebullitive `CH4g`) should stay on `Fixed(0.0)` by caller choice.
- **Checkpoints:** Unconsumed resets live in `StepState.reservoir_pending`. When restoring a checkpoint and applying forcing, always **restore first, then configure** (`set_state(checkpoint)` before `set_boundary(...)`). Updating $H$, `conc`, $S$, $D$, $\alpha$, constants, or the active set of reservoir species triggers zero Numba recompilations.

See also {ref}`sphx_glr_gallery_column_plot_monolithic_reservoir_swi.py` for a full worked sediment-reservoir simulation with budget and closure diagnostics.
