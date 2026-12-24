# Numerical Checks, Mass Balance, and Negative Policies

Inspect stability and accuracy advisories before running with `check()`, verify exact discrete conservation with `mass_balance()`, configure negative-concentration handling, and compute boundary fluxes accurately.

## Pre-run numerical checks (`check()`)

```python
print(column.check())
column.solve(verbose=False)
balance = column.mass_balance()
print(balance)
assert balance.closes(1e-12)
```

- `model.check(dt=...)` evaluates a proposed step width without mutating the model.
- For `Column`, `check()` reports grid spacing range, maximum stretch ratio (advisory above `2`), local Péclet, Courant, and effective Fourier numbers, and explicit reaction step limits at the initial state (or live streaming state).
- Under `coupling='monolithic'`, `check()` notes that `splitting` and `time_weight` are ignored.
- Unused constants and rates appear in the check report and trigger `UnusedNameWarning` at run start.
- With declared `units`, `check()` prints physical units alongside every limit.

## Discrete mass balance (`mass_balance()`)

After solving or stepping, `model.mass_balance()` returns a `MassBalance` snapshot covering all completed steps since the last `reset()` or streaming `set_state()`:

- **Column:** amounts are per bulk area (`concentration * length`), with `top_flux`, `bottom_flux`, and `nonlocal_` **positive outward** from the column. `balance.unit` holds the areal amount unit (for example `'cm*mmol/L'`), which can be passed directly to `column.convert(value, balance.unit, 'mmol/m2')`.
- **Batch:** each species holds length-`N` arrays in concentration units covering reaction, clamp, Henry, and acid-base changes.
- `balance.closes(rtol=1e-12)` checks that every species' relative residual is within `rtol`.

Inspect individual boundary and bioirrigation exchanges with `column.boundary_flux(name, idx)` and `column.nonlocal_exchange(name, idx)` (pass `rate=True` to divide by step width).

## Negative-concentration policies

Set `negative_policy` on `Batch` or `Column`, and override per species via `add_species(..., negative_policy=...)`:

| Policy | Behavior |
| --- | --- |
| `'clip'` (default) | Legacy floor applied at the reaction commit only (`0` for explicit solvers; `[1e-16, 1e16]` for SciPy and `batched_stiff`). Clamping requires kinetics. |
| `'raise'` | Checks inputs and every transport, equilibrium, and reaction stage before committing outputs; raises `NegativeConcentrationError` if any value falls below `-tolerance`, retaining small negatives within tolerance. |
| `'allow'` | Permits signed concentrations (such as background charge `Bg` or `Temperature`). |

### Policy resolution priority

| Priority | Source |
| --- | --- |
| 1 | Explicit species `negative_policy`. Contradictory `allow_negative` raises `ValueError`. |
| 2 | `allow_negative=True` (default for `Temperature`, internal `TIME`, and `add_background_charge()`). |
| 3 | Solver-owned `pH` uses `'allow'` under model policy `'raise'`. |
| 4 | Model-level `negative_policy`. |

### Tolerances and positivity guards

- Default tolerance (`negative_tol=None`): $\text{atol}_s + \text{rtol} \cdot \text{scale}_s$, where $\text{atol}_s$ is the species (or model) `atol` and $\text{scale}_s$ is the largest finite $|C|$ across stage inputs and outputs.
- Explicit `negative_tol >= 0`: fixed absolute threshold in concentration units (`0.0` rejects any finite negative value).
- On adaptive solvers, `'raise'` species enter regular rate positions as $\max(C, 0)$ and keep the $10^{-16}$ floor only inside singular positions (`log`, `log10`, `sqrt`, denominators, non-regular power bases, comparisons).
- On `batched_stiff` ROS3 (both backends), `'raise'` species with positive tolerance reject trial steps crossing from $y \ge 0$ below $-\text{tol}$ and retry at $0.45 h$, counted in `reaction_solver_stats.node_positivity_rejected`.
- On `batched_stiff` ROS3 (both backends), the solver also rejects a trial step when the predicted reverse transfer through a clamped rate exceeds tolerance. When another clamped rate takes over, the solver checks the net effect before rejecting. These rejections are part of `node_rejected`.
- `model.clamp_count` returns a snapshot (`total`, `by_species`, `beyond_tolerance`, `max_correction`, `floor_lifts`, `ceiling_clips`) since the last reset.
- Catch `NegativeConcentrationError` from `porousmedialab`; call `reset()` or `solve()` before restarting after an error.

## Transport stability and positivity

| Setting | Effect |
| --- | --- |
| `time_weight=0.5` (default) | Crank-Nicolson, 2nd order in time for smooth transport. Sufficient positivity condition for uniform pure diffusion: $D\Delta t / \Delta x^2 \le 1$. |
| `0.5 < time_weight < 1.0` | Theta-method, 1st order in time. |
| `time_weight=1.0` | Backward Euler, 1st order in time. Unconditionally non-negative with `'upwind'`/`'auto'` advection and `'danckwerts'` inlets. |
| `advection='central'` (default) | Centered advection; may oscillate when face $\text{Pe} > 2$. |
| `advection='upwind'` | 1st-order donor advection everywhere (adds numerical diffusion). |
| `advection='auto'` | Upwinds faces where directional or boundary $\text{Pe} > 2$; centers remaining faces. |

Inspect face and boundary Péclet, Courant, and Fourier numbers directly via `porousmedialab.desolver.transport_diagnostics(...)`.

## Boundary flux estimation vs. realized `boundary_flux()`

`column.boundary_flux(species)` reports the exact discrete flux realized by the transport step and is the authoritative quantity for mass budgets.

`estimate_flux_at_top(species, idx=..., order=4)` and `estimate_flux_at_bottom(...)` instead evaluate a one-sided finite-difference derivative of order 1 to 4 on the stored post-reaction profile, returning outward-positive flux ($-J$ at top, $+J$ at bottom, where $J = \kappa(-D\,\partial C/\partial x + w C)$):

```python
flux_top_last = column.estimate_flux_at_top("O2", idx=-1)
flux_bot_2nd = column.estimate_flux_at_bottom("O2", order=2)
```

Because it differentiates the post-reaction profile over `order + 1` boundary nodes, a porosity discontinuity or reaction front thinner than roughly three cells can bias the estimate. Prefer `boundary_flux()` (or `StepReport.top_flux` / `bottom_flux`) for budgets, and note that `estimate_flux_*` is not available for `ColumnWaterFlow`-bound species.
