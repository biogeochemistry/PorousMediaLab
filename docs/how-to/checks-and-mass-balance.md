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
- For `Column`, `check()` reports transport diagnostics and explicit reaction step limits at the initial state (or live streaming state). Columns built with an explicit grid also report the grid spacing range and maximum stretch ratio, with an advisory above `2`.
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
| `'clip'` (default) | Negative values are lifted at the reaction commit only: to `0` with explicit solvers, to `1e-75` with SciPy and operator-split `batched_stiff`. `coupling='monolithic'` lifts them to `0`. For a species with a singular position (see below) SciPy and operator-split `batched_stiff` keep at least `1e-16`. They also limit values at `1e16`. Clamping requires kinetics. `batched_stiff` also retries a step in which such a species runs out. |
| `'raise'` | Checks inputs and every transport, equilibrium, and reaction stage before committing outputs; raises `NegativeConcentrationError` when a value falls below `-tolerance` (with operator splitting and default `negative_tol`, non-input stages compare against pre-existing deficits as described below), retaining small negatives within tolerance. |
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
- With operator splitting and the default tolerance, any negative value already in the profile before a stage (including one accepted earlier, left by an `'allow'` policy switch, or restored from a warm `StepState`) acts as a floor and does not stop a later stage on its own, although the limit shrinks when the species runs out. A value below the limit stops the run only if one of these is true:
  - In a reaction or an equilibrium, it is lower than before the stage.
  - In transport, it is lower than the lowest value of the profile before the stage (counting fixed-boundary nodes as `0`).
  - In transport, its new part is itself below the limit. The new part is what remains after subtracting the existing deficits, moved by the same transport step.

  A negative fixed boundary value has to stay within the current limit. Transport can add small deficits, in parts within the limit, down to the depth of the lowest existing value, and the run does not stop. Inputs, including `set_state(mapping)`, only have to be below the limit to stop the run; restoring a `StepState` runs without an input check.
- Explicit `negative_tol >= 0`: fixed absolute threshold in concentration units (`0.0` rejects any finite negative value).
- On adaptive solvers, rates read `'clip'` and `'raise'` species as $\max(C, 0)$, so a rate such as `k * C / (Km + C)` is practically 0 when the species is used up. Comparisons and divisors such as `Km + C` read $\max(C, 10^{-75})$, so an on/off test such as `C > 0` stays true when `C` is 0.
- Singular positions read $\max(C, 10^{-16})$: the argument of `log`, `log10` or `sqrt`, a divisor that is 0 when its species are used up (`X / C`, `A / (A + B)`, also with a number up to `1e-15` as a guard, as in `C / (C + 1e-20)` or, for any constant `k`, `C / (C + k * 1e-20)`), a comparison with a number above 0 and up to `1e-15`, the base of a power, unless its exponent is a finite numeric literal equal to 0 or at least 1 (`A**2` and `A**1.5` are not singular, `A**0.5` and `A**n` are), `%`, `//`, `and`, `or`, a conditional expression, and other functions. If a species has one anywhere in the model, a `'clip'` species reads at least $10^{-16}$ in the whole model (SciPy and operator-split `batched_stiff` also store it), and a `'raise'` species also reads $10^{-16}$ in its comparisons and divisors. If a comparison sets two species against each other or adds them, as in `A > B` or `A + B > K`, a singular position of one counts for both.
- If two of the constants, functions, rates and species have the same name, such as a constant `R` and a rate `R`, the model keeps the reads of version 4.34.1. The same applies if one of them is named `np`, `where`, `abs`, `absolute`, `exp`, `log`, `log10`, `sqrt`, `sin`, `cos` or `tan`. Rename it.
- A species that starts at exactly 0 stays at 0 under a growth rate such as `mu * B`, as long as nothing else supplies it. For species with `'clip'` or `'raise'` the model looks for this once, before the first step, with the constants and boundary values of that moment, and gives one warning. This is a quick look at the expressions and not a proof: it reads the signs of the terms, not their sizes, so it can name a species that loses more than it gains, and it can miss one. A boundary table, function or schedule counts as a supply, also while its values are 0. Set a small positive `init_conc`, for example `1e-6`, as the inoculum. A `'clip'` species that keeps $10^{-16}$ can still grow from it.
- On `batched_stiff` ROS3 (both backends), `'raise'` species with positive tolerance reject trial steps crossing from $y \ge 0$ below $-\text{tol}$ and retry at $0.45 h$, counted in `reaction_solver_stats.node_positivity_rejected`.
- On operator-split `batched_stiff` ROS3 (both backends), `'clip'` species use the same retry when a trial crosses below the negative of the larger of the species `atol` and $1.4 \times 10^{-14}$ of its initial profile peak. With a sink that vanishes at depletion and completes with this floor, clipping adds about that much or less per node and call. At `atol=1e-6` the round-off term dominates for a profile peak above about `7e7`. `negative_tol` does not set the `'clip'` floor.
- Without such a floor, that is with `negative_policy='allow'` or with `'raise'` and `negative_tol=0`, a long `batched_stiff` step can run through the point where a species is used up, and the error estimate can miss this. The species then ends below zero, sometimes by much more than its `atol`. `'allow'` keeps the value without a warning, and `negative_tol=0` raises `NegativeConcentrationError`. A smaller `atol` or `dt` helps only in some models. Use `'clip'` for a species that must not be negative. `'raise'` with the default `negative_tol` rejects such a step only if the species ends more than its tolerance below zero. This tolerance grows with the largest value in the profile, so a smaller negative value can stay in the result.
- With `coupling='monolithic'`, `'clip'` species that take part in a reaction use the threshold $-\text{atol}_s$ as well. The solver can repeat an internal step with half its size for three reasons. First, a species ends below the threshold, and at both ends of the step its reactions would take less without it, by more than one `atol`. Second, a species that ran out in one of the nodes, or another such species beside it, would refill, and the step does not capture that. Third, the sinks of a species that is held slightly below zero change their shares during the step, by enough to change a partner by more than the tolerance of this check. The second and the third test also cover, in every column step, `'raise'` species within one `atol` of zero, in all nodes in which their net reaction rate falls as their concentration rises. They do not cover them with `negative_tol=0`. The third test sees only species that are slightly below zero, not those that rest at a positive value. `monolithic_solver_stats.positivity_rejected` counts all three. If the column step of a model with such species, or with clamped rates that the solver checks ([which ones](species-and-reactions.md)), ends with a solver error, the whole column step is solved again. If a `'raise'` species takes part in a reaction and the model also has a reacting `'clip'` species or a clamped rate that the solver checks, the next solve keeps the other checks, and the second and the third test cover `'raise'` species in it only after a `'clip'` species ran out. If this solve fails too, or in all other models, the last solve runs without these checks and without the check for clamped rates that switch off. The model gives one `RuntimeWarning` for each of the two kinds, after the first such solve that passes the check of negative concentrations and is committed. `monolithic_solver_stats` counts the work of all solves of the column step, and its step sizes are those of the last one.
- Clipping can add mass even when the check completes: about the threshold for a sink that vanishes with its reactant, and more for a sink that ignores its reactant (`R = k`), alone or beside other sinks, for a concentration that transport has already made negative, and for a species that keeps the floor of $10^{-16}$. With `coupling='monolithic'`, a `'clip'` species that is at most 0.1 `atol` below zero for one of these reasons, beside another one that ran out, can pass its supply to its products before this deficit is filled, up to 0.1 `atol` of this species per node and step.
- `A / (A + B)` does not vanish when both species are used up, so it can still create product. Add a small constant: `A / (A + B + 1e-6)`.
- Write `1e-6` for such a constant, not a tiny one. A named constant such as `eps = 1e-20` is not recognised as a guard: a solver can stop with an error when the species run out, also for `C / (C + eps)` with one species that has a supply.
- With `Omega = Me * S / Ksp`, the saturation rate `k * (Omega - 1)` stops when the metal is gone. `k * (1 - 1 / Omega)`, `k * log(Omega)`, `k * (sqrt(Omega) - 1)` and `k * (Omega**n - 1)` with a named `n` have a singular position of `Me`. If `S / Ksp` is above 1e16, they continue without the metal, also inside `where(Omega > 1, ..., 0)`. Multiply such a rate by `Me / (Me + 1e-6)`, with a number at or above `atol`. A rate that only reports `log10(Omega)` has the same effect on the whole model. Compute such a value after the run.
- A solver can stop with an error when something keeps supplying a metal at a very small `Ksp`. Give the metal an `atol` of about `Ksp / S`, but not below `1e-18`: `add_species('Me', ..., atol=1e-18)`. With `coupling='monolithic'` or with `log(Omega)`, the run can still stop.
- A state saved by a version before 4.35.0 can hold `1e-16` for a species that was used up. Rates still read this value. Set it to 0 if no reaction consumes the species.
- If a node reaches `ode_max_substeps` or its step size underflows after such a retry, the solver repeats that node without the `'clip'` floor and keeps the `'raise'` floors. If the node also had retries for lost supply (see "Supply above a saturated uptake" in [species and reactions](species-and-reactions.md)), the solver first repeats it without those retries and with the `'clip'` floor. If the node had retries because of a large curvature (see [solvers](../science/solvers.md)), the solver gives up these first and keeps the check for lost supply in that pass. It gives up the floor only if these passes fail too. The passes without the floor start with both checks again. If the ROS3 call ends with a solver error after a positivity rejection, the solver repeats the whole call without the `'clip'` floors, including the usual backend and SciPy fallback paths. A repeat that passes the negative-concentration check gives one `RuntimeWarning` per model. The clip can add mass there. Set `atol` at or below a third of the smallest half-saturation constant, for example `add_species('NH4', ..., atol=3e-8)` for `Km = 1e-7`, or use a smaller `dt`. After a whole-call repeat, `reaction_solver_stats` reports only the replacement pass.
- In a mixed `'clip'` and `'raise'` model, the finer steps can detect a negative value that an earlier version stepped over. The normal `'raise'` policy applies, and a value that fails the check above (for default `negative_tol`, a new or deeper deficit below tolerance) raises `NegativeConcentrationError` without retrying the call.
- On `batched_stiff` ROS3 (both backends), the solver rejects a trial step if its second stage is too far from the linear prediction, because the error estimate can be small by chance (see [solvers](../science/solvers.md) for the limits). The solver also rejects a trial step when the predicted reverse transfer through a clamped rate exceeds tolerance. When another clamped rate takes over, the solver checks the net effect before rejecting. It also rejects a trial step if a clamped rate switches on late inside it, the second stage sees little or none of the rate, and both the estimated transfer and the argument of the clamp at the trial end exceed their tolerances, or, in operator-split runs, if its check finds that the step loses supply of a species near zero because its uptake is saturated. If the argument of a clamp contains a product such as `Fe * S`, or a species multiplies a hand-written clamp, and the argument falls below zero in the second stage, the solver takes the step again as two halves. It rejects the step if the two ends differ by more than the tolerance. These rejections are part of `node_rejected`. The halves count as evaluations, not as attempts. With such a clamp, set `ode_max_substeps` to a few hundred or more (default 4096). When the 24 retries of a check (for products: half of the attempts in a pass) are used up or a smaller step could not advance time, this check no longer rejects the step. Retries for a large curvature also count towards this half. If the solver accepts the step, it counts it once in `node_crossing_unresolved`. The check of the second stage has no such limit and does not count there. It is off only when a failed node repeats its call without it.
- `model.clamp_count` returns a snapshot (`total`, `by_species`, `beyond_tolerance`, `max_correction`, `floor_lifts`, `ceiling_clips`) since the last reset. `floor_lifts` counts only species that keep $10^{-16}$.
- Catch `NegativeConcentrationError` from `porousmedialab`; call `reset()` or `solve()` before restarting after an error.

### Species that run out inside a step

With `negative_policy='clip'`, a species that runs out inside a reaction step can end below zero. Clipping removes the negative value and leaves the extra turnover in the products, which creates mass. The size depends on the reaction solver (`k` is the maximum rate):

| Reaction solver | Mass created per node and step |
| --- | --- |
| `batched_stiff`, operator-split | About one `atol`, or $1.4 \times 10^{-14}$ of the initial profile peak if that is larger, for a sink that vanishes with its reactant and completes with the depletion floor. The 4.34.0 tests reached about `0.56 * k * dt` for a Monod sink with `Km` far below `k * dt` and about `0.8 * k * dt` for a fast-dissolving mineral. |
| `rk4`, `butcher5` | Up to `k * dt`, and more for `k * A / (Km + A)`, because a negative `A` can come close to `-Km`. These solvers have no error control. |
| `scipy`, `scipy_sequential` | In a test with a Monod sink (`Km = 1e-9`, `k * dt = 0.1`) at default tolerances: 0.7 times `atol` with `'LSODA'`, 2 times with `'Radau'`, 14 times with `'BDF'` and 335 times with `'RK45'`. A smaller `Km` can give more. With a fast-dissolving mineral and the same `k * dt`: about `0.2 * k * dt` with `'LSODA'`. |
| `batched_stiff` with `coupling='monolithic'` | About one `atol` for a sink that vanishes with its reactant when the depletion check completes. Earlier versions created up to `0.5 * k * dt`, and up to twice the right amount of mineral from a metal that precipitates completely. |

**How to see it**

- `model.mass_balance()['O2'].clamp` is the amount that clipping added. Compare it with `.reaction`.
- A balance can still satisfy `closes()` because clipping is a term in the balance.
- `model.clamp_count.beyond_tolerance` above zero means that at least one clip was larger than the tolerance. `max_correction` is the largest one.
- For `rk4` and `butcher5`, `solve()` checks the initial state for `ReactionStepWarning`, and both solvers emit `ReactionStepWarning` once per model on the first reaction step in which the reactions take a `'clip'` species below zero by more than its tolerance. If a species was already negative after transport, only the further fall counts. A run without this run-out warning can still have inaccurate products (for example when the step is unstable without such a fall; see the initial check). Compare products with `batched_stiff` or check the balance when depletion can occur.
- The concentration of the species itself can look right. Check its products.

**What to do**

- Use operator-split `batched_stiff` when a species can run out.
- With `rk4` and `butcher5`, a smaller `dt` may not help if `Km` is small. Set `negative_policy='raise'` to stop at the first such step.
- With SciPy solvers, lower `rtol` and `atol`.
- With `coupling='monolithic'` and `'clip'`, a species that runs out can still create product in these cases. `mass_balance()[name].clamp` is the amount that clipping added back to this species, not the amount of product. `clamp_count.beyond_tolerance` counts only clips above the tolerance. Use operator split, or set `negative_policy='raise'`: the solver then takes smaller steps or stops with an error.
- If a species that ran out gets a short pulse of supply, use a shorter column step. The solver tests the refill of the species at a quarter, at the middle and at the end of an internal step, so it can miss a pulse that lies between these points.
- A species that grows from trace level by its own rate, for example with `mu * A`, can be missed after it ran out or after its sink ended. The result can then be far too low, even zero, without a message. Repeat such a run with a smaller `max_step` and a smaller `atol` of this species together, for example `max_step` at 1/50 of the simulated time and `add_species('A', ..., atol=1e-8)` instead of `1e-6`. Use the result only if both runs agree. One of the two changes alone often misses the same growth.
- If a species that ran out stays below its `atol` afterwards and still feeds a product, lower the `atol` of this species if the product matters. Changes below `atol` can be poorly resolved.
- If a sink can end while its species is at trace level, below its `atol`, use a smaller `dt` or set `max_step`. The solver tests the refill of a `'clip'` species only after one ran out in the same column step, and then also for other reacting `'clip'` species near zero in the same nodes. It never tests a `'raise'` species with `negative_tol=0`. Without this test one internal step can pass over the end of the sink, and the supply of this step is lost without a message. A column step that ends when the sink ends avoids the loss.
- With `coupling='monolithic'`, the supply of a `'clip'` or `'raise'` species that rests at a positive value below its `atol` can go to the wrong product. This happens if one of its sinks ends inside an internal step and another one takes over. There is no message, and `mass_balance()` does not show it. Use `rtol=1e-5` and `atol=1e-8` for such a model, and repeat the run with `max_step` at 1/50 of the simulated time as a check: of 93 random models with this error, all with `'raise'`, the smaller tolerances alone cured 91 and `max_step` alone cured 45.
- With `coupling='monolithic'`, a `'clip'` species that a fast sink holds below its `atol` can stop the run with `attempt_limit`, or its products can get too much mass, which `mass_balance()` shows only as the `clamp` of this species and of its products together. Set both `negative_policy='raise'` and `atol=1e-8` for this species (with `'raise'` alone, fast diffusion can put its products at the wrong depth): of 1,998 random models with such a species, 397 stopped and 44 made more than 1 % too much product with `'clip'`, and one stopped and none made too much with these two settings. If the species then falls below zero by more than its tolerance, the run stops with `NegativeConcentrationError`, where `'clip'` would set it to 0 and go on.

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
