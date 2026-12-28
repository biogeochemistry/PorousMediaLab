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
- There is **no silent fallback** to operator splitting or another backend. Failures (`attempt_limit`, `underflow`, `nonfinite`, `singular`, `ph_root`) raise `MonolithicSolverError` (a subclass of `NumericalInstabilityError`) and leave the model at its pre-step state. There is one exception: in a model with reacting `'clip'` or `'raise'` species or with clamped rates that the solver checks, the same solver first repeats the failed column step with fewer or without checks, and it raises only if this fails too. The first repeat that succeeds gives a `RuntimeWarning` ([details](checks-and-mass-balance.md)).
- **Positivity policy:** Under `negative_policy='raise'`, each species receives a positivity floor fixed from its opening state $\min(-\min(\text{negative\_tol}, 10\,\text{atol}), \min(0, \min_n C_0))$. Setting `negative_tol=0.0` disables the in-step guard while still checking at commit; prefer `negative_tol=None` (default) or positive `negative_tol`. Events are counted in `MonolithicSolverStats.negative_policy_events`. Under `negative_policy='clip'`, the solver can retry a step in which a species runs out. Under both policies, it can retry a step in which a species near zero would lose its supply or send it to the wrong product ([details](checks-and-mass-balance.md)).
- **Ledgers and statistics:** Each `StepReport` populates exact discrete boundary fluxes, `nonlocal_`, `reaction_amounts`, `clamp_amounts`, per-reaction bulk amounts `rate_amounts` (weighted by carrier capacity), and per-step `monolithic_solver_stats` (`MonolithicSolverStats`). Cumulative stats live on `column.monolithic_solver_stats` and are stored in `StepState` checkpoints (which carry a `'monolithic'` schema marker).
- **Zero recompilation:** Call `reaction_backend.prepare(column)` once before stepping. Updating diffusion, constants, or boundary values between steps triggers zero Numba recompilations.

### Fail on a repeated step

Check the report after each step if your application requires all solver
checks to pass, even when the model has already warned about an earlier
repeat or unresolved crossing.

```python
stats = column.step(dt).monolithic_solver_stats
if stats.failed_solves or stats.unresolved_crossings:
    raise RuntimeError("The monolithic step repeated a solve or accepted an unresolved crossing")
```

The check runs after the step commits. To discard that step, save a checkpoint
before calling `step()` and restore it with `set_state()` before raising.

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
