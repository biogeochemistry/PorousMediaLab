# Troubleshooting

Common numerical and configuration issues and how to resolve them.

## Oscillations or spurious spikes in a `Column`

- **Cause:** Central advection (`advection='central'`) with local Péclet number $\text{Pe} = |w|\Delta x / D > 2$, or a `Flux` (`'neumann'`) boundary on an advective inlet.
- **Fix:** Run `print(column.check())` to locate high-Péclet faces. Use `TotalFlux(...)` (`'danckwerts'`) at inlets, switch to `advection='auto'` (or `'upwind'`), or refine `dx` / `dx_max` in `stretched_grid()`.

## `NegativeConcentrationError` under `negative_policy='raise'`

- **Cause:** A concentration fell below `-tolerance` during transport, equilibrium, or reaction.
- **Fix:** Inspect the error message (which reports species, node, depth, stage, and value).
  - For transport overshoots, switch to `time_weight=1.0` and `advection='auto'`, or reduce `dt` so $D\Delta t / \Delta x^2 \le 1$.
  - For monolithic columns (`coupling='monolithic'`), avoid `negative_tol=0.0` (which flags truncation-level undershoots ahead of a sharp front); use `negative_tol=None` (default) or a positive `negative_tol`.
  - With operator splitting and the default `negative_tol`, a deficit already in the profile before a stage (for example one accepted within the tolerance of its step) can stay in the result, also after the species has run out. Transport can then add further deficits in parts within the tolerance, down to the depth of the lowest existing value (counting fixed-boundary nodes as `0`). Set an explicit `negative_tol` to `0` or below the unwanted deficit if it must stop the run.
  - For intentionally signed species (such as background charge or temperature), pass `negative_policy='allow'`.
  - Always call `model.reset()` or `model.solve()` before restarting after an error.

## Trace species lose accuracy or stall

- **Cause:** Default `atol=1e-6` is too coarse compared to trace concentrations (for example $10^{-9}\;\text{mol/L}$).
- **Fix:** Pass `add_species(..., atol=...)` per trace species or lower the model `atol`. Keep `atol <= negative_tol` when both are explicitly set under `negative_policy='raise'`. For stiff trace sinks starting below `atol`, prefer `ode_method='batched_stiff'` or `'scipy'` over `'scipy_sequential'`.

## `ReactionFallbackWarning` or `ReactionBackendWarning`

- **Cause:** An expression uses a construct outside the analytical ROS3 grammar, a Jacobian entry became non-finite, or `numba` is not installed for `reaction_backend='compiled'`.
- **Fix:** Inspect `model.reaction_solver_stats.last_fallback` and `last_backend_fallback`. Stick to portable operators and functions (`exp`, `log`, `log10`, `sqrt`, `sin`, `cos`, `tan`, `abs`, `where`), replace legacy `t` with `TIME`, and install `porousmedialab[fast]` for compiled execution.

## `MonolithicSolverError` during `step()`

- **Cause:** Internal Rodas3 substep failure (`attempt_limit`, `underflow`, `nonfinite`, `singular`, or `ph_root`). The model is automatically rolled back to its pre-step state.
- **Fix:** Check for depleted reservoir underflow (negative `Reservoir(..., source=S)` draining below zero), tighten or cap `max_step`, inspect `check()` for unscaled parameters, or verify acid-base electroneutrality with `background_charge_for_ph()`.

## `Calibrator` stops near the starting value

- **Cause:** Default `rtol=1e-3` introduces adaptive step-size noise (~$10^{-4}$) between nearby parameter evaluations, corrupting finite-difference Jacobians.
- **Fix:** Tighten model tolerances (for example `rtol=1e-6`, `atol=1e-9`) or use a fixed-step solver with small `dt`, and verify `sigma` weighting on multi-scale species.

## `estimated_rates` is all zeros after `solve()`

- **Cause:** Adaptive reaction solvers (`'scipy'`, `'scipy_sequential'`, `'batched_stiff'`) skip rate recording during integration for speed.
- **Fix:** Call `model.reconstruct_rates()` before accessing `model.estimated_rates` or calling rate plotting methods.

## `RichardsConvergenceError` on dry soils

- **Cause:** Very dry initial pressure heads on steep van Genuchten curves cause extreme hydraulic conductivity contrasts.
- **Fix:** Increase `max_steps`, lower `dt_initial` and `dt_min`, refine vertical spacing near the infiltrating surface, or relax the initial dryness where physically acceptable.
