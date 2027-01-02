# Changelog

All notable changes to PorousMediaLab will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.0.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [4.37.8] - 2027-01-02

### Fixed
- The adaptive operator-split solvers (`scipy`, `scipy_sequential` and `batched_stiff`) now cut a reaction call at changes they find in ordered comparisons of `TIME` and constants. `batched_stiff` also cuts at the bends of `abs()` of such expressions. This helps the solver account for a short supply or uptake pulse inside a step. Each piece reads `TIME` within its cut boundaries. In such a model, each step of `solve()` and `step()` now starts at the time of the model. Before, the rounding of `TIME` could add up over many steps and start a switch some last digits too early or too late. If a piece fails, the solver repeats the original call without cuts. The results of models with such a switch change, most where a pulse is shorter than `dt`. `rk4` and `butcher5` are unchanged. See "Model time" in the guide on species and reactions for the forms that can cut a call.

## [4.37.7] - 2027-01-02

### Fixed
- Adaptive reaction solvers now warn when a reaction step takes a `'clip'` species more than 30 node tolerances below zero. Clipping can leave excess turnover in the products. The warning appears once per model. For a transported species in the coupled solver, only what the net reaction sink at the clipped end state can take in one step counts. Transport can cause the rest of the fall. Concentrations and solver counters stay the same. With `rk4` and `butcher5`, the check for this warning could stop a step under `np.errstate(under='raise')`. It no longer does.

## [4.37.6] - 2027-01-01

### Fixed
- `batched_stiff` (operator split) now solves a call in which a concentration stays at the threshold of a switch, for example `O` at `Oc` with the uptake `where(O > Oc, V, 0)` and a supply below `V`. Before, such a run stopped with `attempt_limit`, or it ended with wrong amounts and no message. If the first pass over a call fails in a cell and has passed one threshold at least three times, ROS3 repeats the call for this cell with a mix of the rates of both sides. A cell that 4.37.5 solves in its first pass keeps its result, bit for bit. Rare cases can still end with wrong amounts and no message: see "Solutions that stay on a switch" in the guide on species and reactions.

### Changed
- A cell can now take up to 16 times `ode_max_substeps` attempts in one call of `step()` with a ROS3 backend, instead of 12, and six instead of four if no species has the policy `'clip'`. `splitting='strang'` doubles these numbers. `reaction_solver_stats.max_node_attempts` can reach ten times the limit, instead of eight. The largest numbers occur only in runs that stop.
- At the end of a call, a concentration that stays at a threshold is now usually directly beside it, on the side where the solution is for the shorter time. So `estimated_rates` of such a switch is the rate of this side, and not the mean rate. Use `mass_balance()` for the turnover.
- `reaction_solver_stats.node_repeated` also counts the repeats with the mixed rates of a switch, and each return of such a repeat to the start of its call.
- With `reaction_backend='compiled'`, NumPy repeats the call for a cell whose first pass fails in a model with switches. Such a call takes longer than the repeats of 4.37.5: eight test models took 8.7 s instead of 0.14 s. Calls that succeed in the first pass, and models without switches, keep their speed.

## [4.37.5] - 2027-01-01

### Fixed
- A power of two whole numbers can have a negative exponent, for example `10 ** -pKa` with `pKa = 7` or `10 ** where(X < 2, -1, 0)`. `'rk4'` and `'butcher5'` gave 0 without a message. For exponents from arrays or `where`, SciPy, `reconstruct_rates()` and the HDF5 export stopped with an error. These powers now have the same value as with floats, with every solver, and `10 ** where(X < 2, 20, 0)` no longer overflows. Whole numbers above `2**53` in such a power and in its result are rounded like floats. Some models keep the old computation of all their powers, for example if such a power selects an element of an array: the guide "Species and reactions" names these cases.
- Arrays of `int8`, `int16`, `int32` and the unsigned types of this size in `constants` no longer wrap around in rates. With `q = 12` (`int8`), `q*q` was -112 with SciPy, `'batched_stiff'` and the monolithic solver.

## [4.37.4] - 2026-12-31

### Fixed
- `ode_method='batched_stiff'` (`Batch`, and `Column` with operator splitting) now compares the rates at the end of each internal step with those that it used, and repeats the step with half its size if they do not agree. Earlier versions evaluated no rate in the second half of a step. So they could miss a rate that ends, starts or changes hands there, and return a wrong concentration without a message. Example: `V * where(O > 0.5, 1, 0)` with `V = 0.1`, that ends at 0.7 of a call with `dt = 1`, gave 0.1 instead of 0.07.
- The solver now also follows a species that grows by its own rate from below its `atol`, if it is not transported (`mobile=False`, or in a `Batch`) and no transported species of the same cell grows by more than one time constant in the step. It also repeats a step in which a species below its `atol` is used up although it has a net gain. The result of such a growth can still be some ten tolerance units off, because `atol` does not limit the error of its start.
- A species with `negative_policy='raise'` and `negative_tol=0` is now treated as one that must not become negative in both backends.
- With `batched_stiff`, a power of whole numbers with a negative exponent that depends on the state, such as `10 ** where(S > Sc, -1, 0)`, no longer stops the run with `ValueError`. `reconstruct_rates()` and the HDF5 export still do, so write `10.0` there.

### Changed
- Results change, mostly to better ones, but not all. Sample at the default tolerances, results more than five tolerance units off in 4.37.3 and now: reaction networks 24 and 15 of 6,057, models with a species near zero 171 and 7 of 950, redox chains with switches 295 and 64 of 3,996, pairs of opposite rates 129 and 0 of 900. None of these models went from right (within one unit) to more than five units off. Single results that were already off can get worse, mostly for a species whose constants lie far below its `atol`. The largest case went from 10 to 552 units, and is right with `rtol=1e-5` and `atol=1e-8`.
- The check usually costs one more evaluation of the rates per call. If the rates at the end of a step do not agree, or if a species rests near zero, it also evaluates the rates once more together with their slopes. In random models with 30 cells, NumPy runs took 1.2 to 1.4 times as much CPU time, and the `vansjo` example with compiled reactions 1.1 times. Models with a rate that switches need more steps: 0.9 to 1.25 times as many attempts in these samples.
- A cell can now take up to eight times `ode_max_substeps` attempts in one run of a ROS3 backend over a call, instead of six.
- Compiled `batched_stiff` models with operator splitting recompile once, and the compilation takes longer: 6 to 10 s instead of 3 to 7 s for five small models, and 68 s instead of 55 s for the `vansjo` example. The compiled code of these small models takes 110 to 170 MB of memory instead of 50 to 120 MB, and Numba keeps it until the process ends. `coupling='monolithic'` is unchanged.
- A solution that stays on a switch, such as oxygen held at the threshold of its own uptake, can still be wrong without a message. After 200 attempts, such a cell takes the steps of 4.37.3. Then `reaction_solver_stats.node_repeated` is above zero.
- With `negative_policy='raise'` and `negative_tol=0`, a repeated step can end slightly below zero where the single step did not, and the run then stops with `NegativeConcentrationError`. Use the default `negative_tol`.

## [4.37.3] - 2026-12-31

### Fixed
- With `coupling='monolithic'`, a species that rests far below its `atol` between a supply and a fast sink could stop the run with `attempt_limit`, create mass, or send its supply to the wrong product or the wrong depth without a message. The solver now keeps the slope of such a sink at zero. If the species ends a step slightly below zero, its next supply fills this deficit before it feeds the sinks. The solver also repeats an internal step if the supply of such a species went to the wrong partner. It does not check this in the water of a `Reservoir`. In 2,516 random models with a species near zero that does not grow by its own rate, stops fell from 77 to 0, finished results more than five tolerance units off fell from 198 to 4, and results within one unit rose from 1,879 to 2,421. In 173 random columns with a `Reservoir` and `'clip'`, stops fell from 43 to 0, and results within one unit rose from 100 to 167.
- The monolithic solver loses a species that grows by its own rate from below `atol` less often, because it repeats a step that is too long for the growth. In 428 random growth models, results more than 5 % off fell from 182 to 83 with `'clip'` and from 269 to 119 with `'raise'`; eight results that were within 5 % are not any more. Such a growth can still be lost without a message: in 34 runs with `'clip'` and 81 with `'raise'`, the species ended near zero (92 and 207 before). With an `atol` of a tenth of the level at the start, all 428 models were within 3 %.
- The monolithic solver loses a supply that depends on `TIME` less often. In 600 single pulses of three shapes, it recovered at least half of the supply in all 240 that lasted 0.3 or 0.5 of the column step, and 238 of these results were within five tolerance units. It can still lose a pulse, above all a shorter one, or if the step finished only without the new limit (it warns then). Set `max_step` to at most a third of the length of the pulse.
- The monolithic solver does not stop with `singular` any more if a species grows by its own rate and an internal step has exactly the length at which the matrix of the step has no solution. It repeats the step with a shorter one.

### Changed
- If a part of a rate that depends only on `TIME` bends by more than a tenth of its largest size inside a column step, the monolithic solver takes internal steps of at most a tenth of this column step. It does the same if a whole rate, or a factor that meets a species, changes by more than half of its largest size. `TIME` inside a switch, such as `where(TIME > 5, 1, 0)`, does not count for this second threshold. The solver uses the smaller of this limit and `max_step`. If the step does not finish with this limit, the solver starts it again without the limit. If that succeeds, it gives one `RuntimeWarning` per model.
- A `'clip'` species now costs the monolithic solver as much per internal step as a `'raise'` species. In a lake model with 200 nodes (compiled, 60 days), the CPU time per internal step rose by 14 % with a flux at the top and by 8 % with a `Reservoir`, and the whole run took 1 % less and 8 % more time. With the NumPy backend, the run took a third more time with `'clip'` and a third less with `'raise'`.
- Compiled monolithic models with reacting `'clip'` or `'raise'` species recompile once. The compilation takes longer: about 155 s instead of 102 s with `'clip'` and 110 s with `'raise'` for the first column step of a lake model with 200 nodes (CPU time with an empty cache).
- Results of monolithic models with a species near zero can change by some tolerance units, also where they were right. Operator-split and `Batch` runs do not change. There, a species that rests below its `atol` can still send its supply to the wrong product if a switch changes its sinks.

## [4.37.2] - 2026-12-29

### Fixed
- The warning for species that start at 0 and only grow from themselves now reads the value of a named constant, as it already does for a number written into the expression. For example, with `R = 'B'` and a negative `k`, `dcdt['B'] = 'k*R'` no longer gives the warning, and `'-k*R'` now does.
- The same warning now checks which parts of a term can be negative. With `non_negative_rates=True`, the default, a rate cannot. With `False`, a rate that has terms of both signs counts as both, and so does a function in both cases. A factor such as `log(X)` or `(X - 1)**3` also counts as both, and so does a species with `negative_policy='allow'`. Results do not change.

## [4.37.1] - 2026-12-29

### Fixed
- The monolithic and ROS3 solvers recognize more spellings of hand-written clamps, including scaled threshold differences, minus signs inside `where()`, and powers from 1 to below 2. ROS3 uses the wider recognition only if 4.37.0 found no clamp candidate in the model. In 900 mixed columns, stops fell from 172 to 4, results more than five tolerance units off fell from 46 to 1, and results within one unit rose from 624 to 881. In 4,800 one-cell batches, results more than five units off fell from 158 to 69 and results within one unit rose from 2,443 to 2,528. In 471 batches with a shared clamp, results within one unit rose from 350 to 471. In 678 one-node columns with supply ending during the step and `negative_policy='allow'`, stops fell from 36 to 13, results more than five units off fell from 167 to 44, and results within one unit rose from 425 to 578.

### Changed
- Compiled monolithic models whose clamped rates are checked for crossings recompile once. Some compiled `batched_stiff` models with hand-written clamps recompile once too. The guide now gives tested advice for species that rest below `atol` with `coupling='monolithic'`.

## [4.37.0] - 2026-12-29

### Fixed
- With `coupling='monolithic'`, a fast clamped rate that crossed its threshold in every internal step could stop the column step with `attempt_limit` or give wrong mineral amounts without a warning. Of 700 random columns with diffusion and one precipitating mineral, 514 finished in 4.36.0 and 69 of these were wrong by more than five tolerance units. With the repeat 700 finish and one is wrong, with a warning.

### Added
- The monolithic solver repeats a column step at smaller tolerances when a watched clamped rate keeps crossing its threshold within one tolerance unit. The solver warns if the repeats leave the cycle unresolved and a result is returned.
- `MonolithicSolverStats` reports `discarded_solves`, `discarded_attempts`, `discarded_accepted_steps`, and `unresolved_cycles` on step reports, model totals, and recorder exports.

### Changed
- Compiled monolithic models with watched clamped rates recompile once for the updated solver.

## [4.36.2] - 2026-12-29

### Fixed
- `change_concentration_profile()` now replaces the stored profile for an immobile column species and uses it from the next step.
- `change_concentration_profile()` now works in a `Batch` and broadcasts a scalar to every cell.
- Profile replacement checks the species, time index, shape, and numeric type before applying the change.
- Integer and `float32` profiles preserve fractional fixed-boundary concentrations in mobile columns.
- Negative time indices in profile replacement now account for fixed-boundary exchange in column fluxes and mass balance.
- `reset()` clears a scheduled boundary end value left over from a failed step.
- Fixed-step run-out warnings name the species with the largest fall even with a tiny explicit negative tolerance.

### Changed
- The export guide documents rate reconstruction, stored rate expressions and string constants, and the omission of depth coordinates from HDF5.
- The numerical checks guide states when grid spacing and stretch are reported and clarifies the rule for regular power exponents.

## [4.36.1] - 2026-12-29

### Changed
- The monolithic solver vectorizes dense LU elimination and reuses the generated driver text across steps. In the first 60 days of the Vansjo stress model, median CPU time per compiled solver attempt fell 4.1% to 7.6% across two fresh builds, using `'clip'` and `'raise'` with fixed and reservoir tops.
- Compiled monolithic models recompile once for the updated solver.

## [4.36.0] - 2026-12-28

### Added
- `MonolithicSolverStats` has four new counters. `failed_solves`, `failed_attempts` and `failed_accepted_steps` give the work of failed solves in a step that was solved again with fewer checks. `unresolved_crossings` counts the internal steps of the kept solve that were accepted although a rate that switches off ran in reverse beyond the tolerance.
- `ReactionSolverStats.node_repeated` counts how often a cell in operator-split `batched_stiff` was started again with a check disabled. Restarts in a pass whose result is discarded count too, and a repeat of the whole call adds one per cell.

### Changed
- Compiled operator-split `batched_stiff` models recompile once for the new counter.

## [4.35.11] - 2026-12-28

### Fixed
- `ode_method='batched_stiff'` (`Batch`, and `Column` with operator splitting) could accept an internal step that was far too long because two parts of its error estimate cancelled. Fast nonlinear reactions could cause this, and the run returned a wrong concentration without a warning. Example with `non_negative_rates=False`: for `r = 200 * X * Z - 50 * Y` with a supply of `1` to `X` and `-0.5` to `Z`, a start at `X = Z = 1` and `Y = 0.1` and `dt = 0.1`, one step returned `X = 0.221` instead of `0.500`. ROS3 now also compares the second stage of a step with its linear prediction. If the difference exceeds 1.65 tolerance units, ROS3 solves it with the matrix of the step. If the solution exceeds 3.3 units, it retries the step with a smaller size. Results may change in models with nonlinear reactions, and rarely in linear models if a species starts a step at zero or a rate is cut at zero. From the same start, a reaction call without such a retry gives the same bits as before.
- Most of the changed results are more accurate, but not all. The new check does not find a rate that switches at a threshold inside a step, such as `where(A > K, V, 0)`. In a model with such a rate, the other step sizes can also make a result worse, or stop a run with `negative_policy='raise'`. With `'allow'`, they can also carry a species that runs out far below zero, as before. Sample: random models with a hard switch on a species with quadratic loss, 36,562 to 44,797 models per tolerance. With `rtol` of 1e-2, 1e-3 and 1e-5, 4,415, 12,723 and 2,396 results became right (within 5 tolerance units) and 524, 382 and 523 became wrong. These models needed 1.2, 2.1 and 1.9 times as many attempts.
- The new check costs 1 to 2 % more attempts in the `vansjo` example and about 3 % in random reaction networks. A fast second-order loss costs more: a species that reacts with itself (`k * A**2`), or two reactants in nearly equal amounts (`k * A * B`), needed up to 3.5 times as many attempts in one-cell tests. In a column this can repeat in every step, because transport brings new reactant. Columns of 51 nodes with `k * A**2` and a fixed concentration at the top needed 1 to 2.8 times as many attempts. Where the results changed, the largest error fell from 3 to 11 tolerance units to 1 to 2. Reaction fronts with `A` and `B` from opposite sides needed at most 4 % more.
- If a cell with such a retry reaches `ode_max_substeps`, its step size underflows, or its rates or Jacobian are not finite at the start of a step, the solver first repeats the call for this cell without the new check. If no other cell ends the call first, this repeat takes the steps that 4.35.10 takes from the same start. So it can still accept a step that is far too long. In one run of a ROS3 backend over a call, a cell can now take up to six times `ode_max_substeps` attempts instead of four. If the solver then repeats the whole call without the `'clip'` floors, up to three more follow for each backend run (before: two). After a singular Jacobian in the compiled backend, the NumPy backend starts the call again. A run can now stop where a step that was far too long jumped over a negative concentration or over a range in which a rate is invalid.
- If several cells of a call fail, the first failure decides how the call ends. The additional passes can change which cell fails first, so the error of another cell can now end a call before the fallback to SciPy. Example: 4.35.10 gave a call to SciPy because of a singular Jacobian in one cell, and now the call stops with `attempt_limit` in another cell. In this case, a larger `ode_max_substeps` can help.
- Compiled `batched_stiff` models with operator splitting recompile once. `coupling='monolithic'` is unchanged.

## [4.35.10] - 2026-12-28

### Changed
- The guide on species and reactions now recommends `where(Ca > K, Ca - K, 0)` for hand-written clamps. A clamp that is on at its threshold, such as `where(Ca >= K, Ca - K, 0)`, can take mineral that should have stayed, without a warning, if a `batched_stiff` step starts exactly at `K`. The solver itself is unchanged.

### Fixed
- `coupling='monolithic'` now always tests whether a `negative_policy='raise'` species near zero loses its supply inside an internal step, or sends it to the wrong product, because one of its sinks ends or changes there. Since 4.35.6, the solver tested `'raise'` species only after a `'clip'` species had run out in the same column step, so a model with only `'raise'` species could lose supply without a message. The solver repeats such a step with half its size and counts it in `positivity_rejected`. The tests cover `'raise'` species with positive tolerance within one `atol` of zero, in the nodes in which their net reaction rate falls as their concentration rises. Results change for models in which this happened, and these models can need more attempts. An attempt of the `vansjo` example with `'raise'` takes about 11 % more CPU time with Numba and about 77 % more without.
- Models with a reacting `'raise'` species can now take internal steps shorter than `16 * eps * max(abs(t), dt)`, with `t` the model time, as models with a reacting `'clip'` species do since 4.35.6. A column step that stopped with `underflow` before can now finish. If a column step of such a model ends with a solver error, for example at `ode_max_substeps`, the solver repeats it with the checks of 4.35.8, and only if this fails too without all checks. The first repeat of each kind that succeeds gives one `RuntimeWarning`.
- `monolithic_solver_stats` now counts the work of failed solves too, if the solver repeats a column step after a solver error. Before, it counted only the last solve.
- Compiled monolithic models with a reacting `'clip'` or `'raise'` species recompile once.
- In NumPy monolithic runs, the check for clamped rates that switch off no longer rejects a step when a change overflows in a species that the rate does not depend on. The compiled check already ignores those changes.

## [4.35.9] - 2026-12-27

### Fixed
- `rk4` and `butcher5` now emit a `ReactionStepWarning` once per model on the first reaction step in which the reactions take a `negative_policy='clip'` species below zero by more than its tolerance. If a species was already negative after transport, only the further fall during the reaction step counts. Earlier versions clipped the species silently when depletion developed after the initial state, leaving excess turnover in its products. The warning names the species with the largest reaction fall relative to its tolerance, the cell or node (and position for `Column`), the step end time, and the reaction fall amount, and recommends `ode_method='batched_stiff'`. All numerical results, rates, clamp counts, and mass balances are unchanged. Programs that turn `ReactionStepWarning` (or all warnings) into errors can now stop on runs where reactions take a `'clip'` species below zero beyond tolerance.

## [4.35.8] - 2026-12-27

### Fixed
- With `negative_policy='raise'` and the default `negative_tol`, a negative value already present in the profile before a stage no longer stops the run with `NegativeConcentrationError` in a later stage. The default limit shrinks with the profile, so a run could stop after a species had run out, although its value had not fallen any further. This affected operator-split runs across all ODE methods (`batched_stiff`, `scipy`, `scipy_sequential`, `rk4` and `butcher5`). In a reaction or an equilibrium, a value that falls further below the limit still stops the run in the same stage. Transport spreads existing deficits to other nodes. There the run stops if a value falls below the lowest value of the profile before the stage (counting fixed-boundary nodes as `0`), or if the part that those deficits do not explain is itself below the limit. A negative fixed boundary value still has to stay within the current limit. Because the check uses the profile entering each stage, a negative value left by an earlier `'allow'` policy or a restored `StepState` acts as the floor in later stages too. Two things can now stay in the result: a small real deficit within the limit of its own stage, which earlier versions often reported one stage late, and small deficits that transport adds in parts within the limit, but never deeper than the lowest existing value. An explicit `negative_tol` works as before.

## [4.35.7] - 2026-12-27

### Fixed
- `coupling='monolithic'` detects a clamped rate that switches off inside a step and would run in reverse, and retries with a smaller step. The check covers the same automatic and hand-written clamps as the operator-split check, if their argument depends on a species and their rate changes one. Earlier versions could remove mineral through a precipitation-only rate. Results change for models in which the predicted reverse transfer of a step exceeds one tolerance unit. If another clamped rate starts in the same node, the step stands as long as the predicted error of the net change is at most two units. Models without such steps are bitwise unchanged. Models in which rates stop in one node after another, as at a moving front, can need many more attempts. After 24 such retries in a row, the solver accepts the step and gives one `RuntimeWarning` per model. Compiled models with such rates recompile once.
- If a monolithic column step of a model with such rates ends with a solver error, it is solved once more without this check and without the checks of 4.35.6. The model gives one `RuntimeWarning`, as in 4.35.6.

## [4.35.6] - 2026-12-27

### Fixed
- `coupling='monolithic'` limits the mass created when a `negative_policy='clip'` species runs out inside a step. When the check completes, the clip adds about one `atol` per node and step or less for a sink that vanishes with its reactant. Both backends reject an internal step that takes such a species below `-atol` if, at both ends of the step, the reactions would take less without the species, by more than one `atol`, and retry with half the step. Earlier versions accepted the step, gave the products the full turnover and clipped the reactant. After such a retry, the solver linearizes slightly negative entries of the reacting `'clip'` species just above zero in the nodes where one ran out. It can also halve a step if one of these species, or a `'raise'` species with positive tolerance and a sink of its own, would refill at a quarter, at the middle or at the end of it and the step does not capture that, for example because its sink ended. It can also halve a step if the sinks of such a species change their shares by enough to affect a partner. Models with a reacting `'clip'` species can also take internal steps shorter than `16 * eps * max(abs(t), dt)`, with `t` the model time, which a metal that precipitates completely needs. A column step that stopped with `underflow` before can now finish. A column step from the same state without a retry of this kind and without such a short internal step is bitwise unchanged. `positivity_rejected` includes the new retries. Compiled models with a reacting `'clip'` species recompile once.
- If a monolithic column step of a model with a reacting `'clip'` species ends with a solver error, it is solved once more without these checks. This second solve can create mass as earlier versions did. The model gives one `RuntimeWarning`, after the first such solve that passes the check of negative concentrations and is committed. In a model that mixes `'clip'` and `'raise'` species, the smaller steps can find a negative value of a `'raise'` species that earlier versions stepped over. The run then stops with `NegativeConcentrationError`.

## [4.35.5] - 2026-12-26

### Fixed
- The operator-split `batched_stiff` solver now checks whether a step loses the supply of a species near zero because its uptake, such as `V * A / (Km + A)` or `where(A > Km, V, V * A / Km)`, is saturated. It retries a step in which it finds such a loss with a smaller step size. Earlier versions could leave such a species near zero for the whole step, without a warning. Results can change for models in which this happened. The check does not find every loss.
- If a cell with such retries reaches `ode_max_substeps`, its step size underflows, or its rates or Jacobian are not finite at the start of a step, the solver repeats the call for this cell once without them. It counts the steps that the check would have rejected in `node_crossing_unresolved`. A `NegativeConcentrationError` does not lead to this repeat.
- Some models need many more attempts. A few runs that completed before can now stop: at the attempt limit in a later call, or with `NegativeConcentrationError` if `negative_tol=0`. With `negative_policy='allow'`, a few can end below zero instead. First try an `atol` of the species at or below a third of `Km`, and keep the default `negative_tol`. The guide on species and reactions has the details, also for the piecewise form.
- Compiled operator-split `batched_stiff` models are compiled once more after the update.

## [4.35.4] - 2026-12-26

### Fixed
- The operator-split `batched_stiff` solver could end a step at wrong amounts, without a warning, if the argument of a clamp is not linear in the species, as in `k * (Fe * S - K)`. Factors in front of a hand-written clamp count as part of its argument, as in `k * M * where(Ca > K, Ca - K, 0)`. If such a clamp is on at the start of a step and the second stage finds its argument below zero, the solver now takes the step again as two halves. If both ends agree within the tolerance and the halves cross no positivity floor, it keeps the end of the halves. Otherwise it retries with a smaller step while the cell has used less than half of its attempts (`ode_max_substeps`). After that it accepts the step and counts it in `node_crossing_unresolved`. This covers the same clamps as the check for rates that switch off. Results can change for models with such clamps. Many of them need more evaluations, and a run that finished before can stop at the attempt limit; raise `ode_max_substeps` then. The cost is high with a very large rate constant, for example for a mineral at saturation; a smaller constant is then much cheaper. A species that follows only one of two opposite rates, such as precipitation and dissolution, can still be wrong; lower `rtol` and `atol` together to check this. Compiled models with such a clamp are compiled once more after the update. Models without such a clamp keep their results.

## [4.35.3] - 2026-12-25

### Fixed
- The operator-split `batched_stiff` solver now retries a step if a clamped rate switches on late inside it, the second stage of the step sees little or none of the rate, and both the estimated transfer and the argument of the clamp at the end of the step exceed their tolerances. The solver evaluates the rates in the first part of a step only, so a rate that started later was left out until the next step, without a warning. The retry aims at the start of the rate. This covers the same clamps as the check for rates that switch off. Results change for models in which this happened. Some models need more attempts; raise `ode_max_substeps` if a run stops at the attempt limit. A rate that switches on and off again inside one step can still be missed. If the argument of a clamp is a product such as `Fe * S`, a step can still end below the threshold while the rate should be on. The next step usually corrects this, but it can happen again; a smaller `dt` helps. While a clamped rate is off, the check needs extra evaluations of the clamp arguments: about 1 % of the run time in `vansjo`, and about 20 % in a small model with `ph_coupling='implicit'` whose clamp reads the pH.

## [4.35.2] - 2026-12-25

### Fixed
- With `scipy`, `scipy_sequential` and the SciPy fallback of `batched_stiff`, an invalid value in a branch that `where()` does not select no longer stops a run, as in `where(Om > 1, k * (Om - 1)**1.5, 0)` with `Om` below 1. Earlier versions raised `NumericalInstabilityError` and advised a smaller `dt`. Two cases still stop a run, also in a branch that is not selected: a Python error from constants alone, as in `k / (K - K)`, and a `NaN` condition in an operation that needs all of its values, such as `if`, `and`, `or`, `not`, a chained comparison, `np.clip()`, `.sum()` or the `where=` option of a NumPy function.
- If an invalid operation makes a used rate or condition NaN, the error of these solvers names the species and the cell. If a `NaN` condition goes into one of the operations above, the error only says that a condition is NaN, or it is unchanged, for example with `.sum()` and `where=`. Two more errors are unchanged: the error of the `batched_stiff` fallback with `ph_coupling='implicit'`, and the LSODA error if LSODA has already failed in the same step.

## [4.35.1] - 2026-12-25

### Fixed
- The operator-split `batched_stiff` crossing check covers hand-written clamps in the form `k * M * where(Ca > K, Ca - K, 0)`, including when `non_negative_rates=False`. Earlier versions could reverse such a rate when it switched off inside a step. Results can change for models with such clamps. With `non_negative_rates=True`, hand-written clamps are not checked if the solver cannot tell from the formulas that every rate used in `dcdt` is nonnegative, for example because of a rate such as `k * (Ca - K)`, `k * (1 - O2 / (Km + O2))` or `where(Ca >= K, Ca - K, 0)`. A very stiff model with hand-written clamps can need more attempts than before; raise `ode_max_substeps` if a run stops at the attempt limit. Write a negative factor with its sign, as in `-k * where(...)` with a positive `k`: the check does not cover a named constant with a negative value. With the default `negative_policy='clip'`, a species that starts at exactly 0 and has a singular position, for example in `sqrt(M)`, is still read as `1e-16`. With a hand-written clamp it can now grow from there, as with the automatic clamp and with SciPy. Like the automatic clamp, the check can miss a reaction that switches on late inside a step. The values at the end of that step can then be wrong, also in a model that was right before this version. In 25 of 3,000 models built for this case, a right value became wrong for one step, by at most 16 %.

## [4.35.0] - 2026-12-25

### Added
- The first `solve()` or `step()` warns if a species starts at 0 and only grows from itself, as in `mu * B`, without another source, a boundary value or an equilibrium. Such a species stays at 0.

### Changed
- On `scipy`, `scipy_sequential` and operator-split `batched_stiff`, a `negative_policy='clip'` species that is used up is now practically 0: the solvers store `1e-75` instead of `1e-16`, and rates read this value or 0. A species that was never there stays at exactly 0. Monolithic coupling uses the same reads and still stores 0. Results change where a `'clip'` species runs out or starts at 0.
- A `'clip'` species with a singular position anywhere in the model keeps `1e-16`, as before. Singular positions are the argument of `log`, `log10` or `sqrt`, a divisor that is 0 when its species are used up (`X / C`, `A / (A + B)`, `C / (C + 1e-20)`, `C / (C + k * 1e-20)` for any constant `k`, not `X / (K + C)`), a comparison with a number above 0 and up to `1e-15`, the base of a power with a named, negative or fractional exponent, `%`, `//`, `and`, `or`, a conditional expression, and other functions such as `heaviside`. If a comparison sets two species against each other or adds them, as in `A > B` or `A + B > K`, a singular position of one counts for both. A named constant such as `eps = 1e-20` in `C / (C + eps)` is not recognised, and the solver can stop when the species runs out. Use `1e-6` there.
- A model in which two of the constants, functions, rates and species have the same name, such as a constant `R` and a rate `R`, keeps the reads of 4.34.1 for all species. The same applies if one of them is named `np`, `where`, `abs`, `absolute`, `exp`, `log`, `log10`, `sqrt`, `sin`, `cos` or `tan`. Rename it.
- A `'clip'` species without a singular position that starts at exactly 0 no longer grows from a hidden `1e-16`, as for `'raise'` species since 4.27.0. If a species should grow from itself, set a small start value, for example `init_conc=1e-6`.
- With a supply above a saturated uptake such as `V * A / (Km + A)`, `batched_stiff` can lose the supply of one step without a warning if `atol` is above a third of `Km` and `A` starts the step close to zero. Earlier versions did this from `1e-16` on, now it can happen from any value above 0. Lower the `atol` of the species.
- Comparisons and divisors such as `K + C` read `max(c, 1e-75)` instead of `max(c, 1e-16)` for species without a singular position. For `'raise'` species this can change results in the last digits. On/off tests such as `C > 0` stay true at zero.
- A state saved by an earlier version keeps its stored `1e-16`. Set it to 0 for a species that no reaction consumes.
- `ClampCount.floor_lifts` counts only the species that keep `1e-16`.

### Fixed
- A saturation rate such as `k * (Me * S / Ksp - 1)` stops when the metal is gone. With `S / Ksp` above 1e16, earlier versions kept precipitating mineral from a metal that was no longer there. This applies to all adaptive solvers and to monolithic coupling. A rate with a singular position of the metal, such as `k * (1 - Ksp / (Me * S))` or `k * log(Me * S / Ksp)`, still continues. Multiply it by `Me / (Me + 1e-6)`, with a number at or above `atol`.
- A hand-written clamp such as `where(Me * S / Ksp > 1, k * (Me * S / Ksp - 1), 0)` is 0 when `Me` is 0, unless the model keeps `1e-16` for `Me` (see Changed). With `'raise'`, earlier versions could dissolve mineral through this precipitation-only rate.
- With `negative_policy='raise'`, a clamped rate with a negative fixed factor, such as `k * (1 - Om) * A` with a constant `Om` above 1, stays 0. Since 4.27.0, `batched_stiff` and monolithic coupling could turn a supplied `A` into product through such a rate, without a warning.
- If LSODA fails, `scipy`, `scipy_sequential` and the SciPy fallback of `batched_stiff` solve the reaction step again with BDF and `rtol` of at most `1e-6`. For `scipy` and the fallback, more than 50,000 evaluations in a tenth of a step now count as a failure. `scipy_sequential` keeps its limit of 500 internal steps. Earlier versions raised `ODESolverError` or did not finish. If BDF fails too, or if a `'clip'` species ends more than `atol` below 0 (or below its value at the start of the step, if that is negative), `scipy_sequential` raises the first error. `scipy` and the fallback try LSODA again with a limit of 50,000 evaluations in each 1 % of the step, and raise its error if this fails.
- `scipy_method='BDF'` could stop at random with `NumericalInstabilityError`, because SciPy reads undefined memory in its first step.

## [4.34.1] - 2026-12-24

### Fixed
- Operator-split `batched_stiff` limits the mass created when a `negative_policy='clip'` species runs out inside a reaction step for sinks that vanish with their reactant and complete with the depletion floor. The amount is about one `atol` per node and call, or `1.4e-14` of the initial profile peak if that is larger. Both ROS3 backends reject a trial that crosses below the negative of that limit and retry with a smaller step, as they already do for `'raise'` species. Earlier versions accepted the step, gave the products the full turnover and clipped the reactant. Results change for models in which a `'clip'` species runs out. `'raise'` and `'allow'` models are bitwise unchanged. `node_positivity_rejected` includes the new retries. Sinks that ignore their reactant can require more attempts and still rely on the clip.
- If a node reaches `ode_max_substeps` or its step size underflows after a positivity rejection, the solver repeats that node without the `'clip'` floor and keeps any `'raise'` floors. If a solver error still ends a call after a positivity rejection, the solver repeats the whole call with the 4.34.0 floors and fallback order. A successful repeat warns once per model. The reported attempt count can reach twice `ode_max_substeps` after a node repeat. After a whole-call repeat, only the replacement pass contributes to the statistics.
- In mixed `'clip'` and `'raise'` models, the finer steps can detect negative values that earlier versions stepped over. `NegativeConcentrationError` still applies at commit. With the default `negative_tol`, a small solver error can also trigger a stop, as in earlier versions. An explicit `negative_tol` lets you choose that limit.

## [4.34.0] - 2026-12-24

### Added
- `ReactionSolverStats.node_crossing_unresolved` counts steps accepted when the crossing check calls for a retry and none is available.

### Fixed
- `batched_stiff` detects reverse transfer when an automatically clamped rate switches off inside an operator-split step and retries with a smaller step (#162). Earlier versions could remove mineral through a precipitation-only rate or deplete a product. Results change for models whose clamped net rates can change sign, such as `k * (Omega - 1)`. Models without such rates are bitwise unchanged.

## [4.33.0] - 2026-12-23

### Changed
- PorousMediaLab now requires Python 3.11 or later. Version 4.32.1 is the last release that supports Python 3.10.
- The optional Jupyter notebook dependencies require Python 3.11.5 or later. The documentation build uses Python 3.13.

### Security
- Updated the locked Pillow, Tornado and Soup Sieve dependencies and the documentation build's Docutils pin.

## [4.32.1] - 2026-12-22

### Fixed
- The monolithic solver avoids repeated steps across the chemistry rate floor for slightly negative concentrations driven upward. The chemistry Jacobian and conservation ledger use the same tangent state.
- The split `batched_stiff` solver rejects below-floor overshoots when reactions drive a slightly negative concentration upward. Genuine crossings still raise `NegativeConcentrationError`.

## [4.32.0] - 2026-12-15

### Added
- `porousmedialab.plot` (lazily exported via `porousmedialab.plot`, Matplotlib and NumPy only, zero global `rcParams` mutation) with ten public functions: `time_depth`, `profiles`, `timeseries`, `panel`, `boundary_fluxes`, `budget`, `closure`, `pathways`, `fit`, and `style` (#167).
- `Calibrator.plot_final_results()` delegating to `porousmedialab.plot.fit()` with sigma error bars and optional residual panels (#167).
- Keyword-only `ax=` support on single-figure legacy plotters in `porousmedialab.plotter`, `show=` and `ax=` on `analytical_solutions` demo functions, `plotter.saturation_index_contour` alias, and `Column.plot_fractions` (#167).

### Fixed
- `Batch.plot('pH')` and `Batch.plot('Temperature')` no longer overwrite their titles with `'... concentration'` (#167).
- `contour_plot_of_delta` contour levels now track the data peak without `+0.1` padding and guard all-zero fields against non-increasing contour levels (#167).
- Legacy plotters (`plot_profile`, `contour_plot`, `plot_depths`, `plot_times`, `contour_plot_of_delta`, `plot_depth_index`, `plot_batch_delta`, `saturation_index_contour`) now accept acid-base diagnostics (#167).
- `plot_depths` and `plot_times` default samples no longer raise on short domains where `(0, 1, 2, 3, 4)` extends past the grid (#167).
- Multi-figure legacy "plot all" helpers now return lists of their created `Axes` (#167).

### Changed
- Legacy time-axis plotters now raise `RuntimeError` on `streaming=True` models instead of silently plotting the 2-sample rolling buffer; `plot_profile`, `plot_profiles`, and `custom_plot` remain supported on streaming models (#167).
- `plot_depths(depths=None)` and `plot_times(time_slices=None)` replace the `(0, 1, 2, 3, 4)` default tuple while preserving the same output on domains that contain `0..4` (#167).

## [4.31.0] - 2026-12-15

### Added
- `porousmedialab.Recorder` for streaming models: `append` with automatic rollback on checkpoint retries and `reset()`, `truncate`, `ledger`, `budget(scope=...)` for `'sediment'`, `'reservoir'`, and `'combined'` balances, `solver_stats`, `from_reports`, `attach`, read-only metadata properties (`units`, `ledger_species`, `rate_names`), and `to_xarray` / `to_dataframe` / `to_netcdf` exports (#166).
- `to_dataframe(include=..., units=...)` supporting `'species'`, `'rates'`, and `'all'` plus an optional trailing `unit` column (#166).
- `to_xarray(cf_metadata=..., include_grid=...)` for CF-style coordinate and version metadata and Column grid coordinates (`porosity`, `control_volumes`) (#166).
- `Lab.to_netcdf` and `Recorder.to_netcdf` exporting CF-style NetCDF4/HDF5 datasets with `engine='h5netcdf'` by default (#166).
- `MassBalance.to_dataframe` and `NumericalCheck.to_dataframe` for tabular inspection of conservation and stability diagnostics (#166).
- `h5netcdf` (`>=1.3`) in the `[export]` extra (#166).

## [4.30.0] - 2026-12-15

### Added
- Exported frozen `Reservoir(height, conc=None, source=0.0)` boundary
  condition for coupling aqueous transported species on `Column`
  (`coupling='monolithic'`) to a finite well-mixed overlying top reservoir
  solved implicitly inside the same Rodas3 and implicit-pH system (#160).
- Implemented structured sparse-C Schur complement kernels
  (`schur_factor_sparse_c`, `schur_solve_sparse_c`) inside the single
  compiled monolithic Numba driver (plus pure-NumPy LAPACK banded mirror)
  with zero warm recompilations across daily updates to `height`, `conc`,
  `source`, `D`, `alpha`, constants, and active reservoir count `m`.
- Implemented conservative step-start equilibration
  `C_eq = (H * C0 + m0 * C0_old) / (H + m0)` for one-shot `conc` resets,
  per-policy reservoir positivity floors with node-0 clip exemption, exact
  accumulated `StepReport.reservoir_top` and `StepReport.reservoir_delta`
  read-only mappings (`None` when no reservoir is attached), and appended
  optional `StepState.reservoir_pending` for bitwise-deterministic restarts
  and rollback.
- Added `CompiledBlockSolver.update_transport()` with contiguous defensive
  copies and shape validation, plus G0 D-48 reservoir benchmark harness in
  `benchmarks/benchmark_monolithic_reservoir.py`.

### Fixed
- `CompiledBlockSolver.factor()` and both `factor_bordered()` methods now
  copy `J_chem` and `C` defensively so later in-place caller mutations cannot
  alter subsequent linear solves (#160).
- `_lu_inplace()` and `_factor_block()` in `_monolithic_numba.py` now reject
  upper-triangular non-finite entries and non-finite `Up_blk` seeds during
  factorization, matching `BandedLinearSolver` parity (#160).
- `Column._stream_transaction()` now preserves and rolls back non-irrigated
  reservoir species state on `MonolithicSolverError` (#160).

## [4.29.0] - 2026-12-15

### Added
- `Column` and `Column.from_grid()` now accept keyword-only
  `coupling='monolithic'` (default `'operator_split'`) and optional
  `max_step` (model time units) for coupled implicit transport, kinetic
  reactions, and implicit pH integration in a single adaptive 3rd-order
  L-stable Rodas3 step with no operator splitting and no silent fallback
  (#159).
- Both `reaction_backend='numpy'` (SciPy LAPACK banded `dgbtrf`/`dgbtrs`)
  and `reaction_backend='compiled'` (disk-cached pure-Numba SCC
  block-Thomas with zero recompilation across `update_diffusion`,
  `set_constants`, and `set_boundary`, warmed via
  `reaction_backend.prepare()`) are supported, along with matrix-free
  `rates_jvp` for exact per-step discrete conservation ledgers.
- Added exported `MonolithicSolverError` (subclass of
  `NumericalInstabilityError`) and frozen `MonolithicSolverStats`,
  appended `rate_amounts`, `monolithic_solver_stats`, `reservoir_top`,
  and `reservoir_delta` fields (with backwards-compatible defaults) to
  `StepReport`, and appended `monolithic_solver_stats` to `StepState`
  with a trailing `'monolithic'` checkpoint schema marker. Under
  `negative_policy='raise'`, each species uses a per-species opening
  positivity floor so opening or imported negative states below
  `-negative_tol` are accepted unless driven below that species'
  opening minimum and are recorded in `negative_policy_events`;
  piecewise-constant boundary schedules resolve per step identically to
  `operator_split`.

## [4.28.1] - 2026-12-14

### Fixed
- In `batched_stiff` (NumPy and compiled ROS3), forward-only clamped rates
  (`non_negative_rates=True`) with a sign-changing argument now use the
  one-sided derivative from above, `max(dg/dy_j, 0)`, at the clamp kink
  (`g == 0`, zero-floored `'raise'` species at `0`), preventing a stiff
  negative slope from linearizing a forbidden reverse flux back into a depleted
  reactant. Expressions whose argument is provably nonnegative on the solver
  domain (such as mass-action, Monod, inhibition, and `where` clamp idioms) keep
  the 4.28.0 IR and generated source unchanged; the nonnegativity proof assumes
  constants and state-independent subexpressions are nonnegative, so a clamped
  rate that places a negative constant in such a position retains the 4.28.0
  tangent. Documented the remaining sub-`atol` kink-crossing limitation when a
  step starts on the active side (`g > 0`) (#155).

## [4.28.0] - 2026-12-14

### Added
- `Column` now supports model time via `TIME` in `functions`, `rates`, and
  `dcdt` across all five ODE methods, Lie and Strang splitting, history and
  streaming runs, `ph_coupling='implicit'`, and `reconstruct_rates()`. The
  internal untransported `TIME` species is registered on demand only when an
  expression has a free `TIME` reference, so columns without `TIME` remain
  bitwise identical in generated source, results, and `StepState` checkpoints.
  `TIME` stays excluded from `state`, `mass_balance()`, `to_xarray()`, and
  `to_dataframe()` (#156).

### Deprecated
- Using the solver step-local variable `t` in `scipy`, `scipy_sequential`, and
  `batched_stiff` expressions now emits a `FutureWarning` once per change of
  the offending expression, pointing to `TIME` and noting removal in 5.0.
  Numerical results for existing models remain bitwise unchanged. Models that
  bind `t` as a constant, function, earlier rate, or lambda parameter emit no
  warning. On `rk4` and `butcher5`, `ExpressionError` for solver `t` now states
  that `'t'` is not model time on any method and recommends `TIME` (#156).

### Fixed
- `reconstruct_rates()` now uses binding-aware solver-time detection matching
  expression validation visibility, so models that bind `t` as a constant,
  function, earlier rate, or lambda parameter reconstruct cleanly instead of
  raising a false `ExpressionError` (#156).

## [4.27.0] - 2026-12-11

### Changed
- On adaptive reaction solvers (`batched_stiff`, `scipy`, `scipy_sequential`),
  `'raise'` species now enter regular rate positions as `max(c, 0)` while
  keeping `max(c, 1e-16)` in singular positions (`log`, `log10`, `sqrt`,
  denominators, power bases other than literal exponents 0 or >= 1, comparisons,
  and other calls). `'clip'` and `'allow'` species are unchanged, and models
  without `'raise'` species remain bitwise identical to 4.26.0 (except for the
  boolean-derivative Jacobian fix below when expressions combine
  predicate-valued tangents). Note: a `'raise'`
  autocatalytic species starting at `B0 = 0` no longer grows from the hidden
  `1e-16` seed; models that need an inoculum must set `B0 > 0`. On
  `scipy_sequential`, stiff sinks starting far below `atol` (for example
  `A0 = 1e-12` with `atol = 1e-8`) can now fail inside LSODA with
  `ODESolverError` instead of `NegativeConcentrationError`; use `batched_stiff`
  or `scipy` for stiff trace sinks (#153).

### Fixed
- Eliminated the residual `k * 1e-16` sink and false partner consumption that
  drained depleted `'raise'` reactants below `-negative_tol` into
  `NegativeConcentrationError` on adaptive solvers (#153).
- Coerced predicate-valued Jacobian tangents to floating-point before unary
  negation and binary arithmetic across all negative policies, fixing
  `TypeError` on negated or subtracted boolean derivatives, wrong sums of
  boolean derivatives (for example `(O2 < 1e-3) * B + (O2 < 1e-2) * B`
  giving `J = 1.0` instead of `2.0`), and compiled lowering rejections (#153).

## [4.26.0] - 2026-12-11

### Added
- `Batch.add_species(..., atol=None)` and `Column.add_species(..., atol=None)`
  accept an optional positive finite per-species absolute tolerance for
  `batched_stiff` (NumPy and compiled ROS3), `'scipy'`, `'scipy_sequential'`,
  and the default negative tolerance (`negative_tol=None`). Species with an
  explicit `atol`, effective policy `'raise'`, and `negative_tol > 0` require
  `atol <= negative_tol`, validated in `check()`, `pre_run_methods()`, and
  reaction calls. The compiled ROS3 backend passes `atol` as a runtime vector
  argument with zero recompilations on tolerance changes, and models without
  per-species `atol` remain bitwise identical to 4.25.1 (#151).

## [4.25.1] - 2026-12-11

### Fixed
- `add_partition_equilibrium()` rejects the generated `pH` as either operand
  when the model has an acid-base system, instead of partitioning a physical
  species against pH values (#149).
- A background charge species registered with `add_background_charge()` can
  no longer be changed by a reaction declared with `add_reaction()`; the
  existing "zero reaction term" check now covers declared reactions (#149).
- `Calibrator.sensitivity()` raises `ValueError` when a bound is NaN, when
  lower exceeds upper, or when the current value lies outside its bounds,
  instead of returning a wrong derivative or not returning (#149).
- `Batch` and `Column` models can be pickled and deep-copied before and after
  `solve()` with every ODE method. Restored models rerun bitwise (#149).
- `rk4` and `butcher5` no longer accept the numexpr reductions `max`, `min`,
  `sum` and `prod`, which combined all nodes instead of acting elementwise.
  Every method now reports them with a `where()` hint (#149).
- `reconstruct_rates()` raises `ExpressionError` naming the expression when a
  rate or function uses the step time `t`, instead of `NameError` (#149).
- Unknown `np.` attributes in expressions raise `ExpressionError` with a
  suggestion before the run (#149).
- `add_reaction()` rejects a net coefficient that overflows float64 or rounds
  to zero in float64, instead of failing later or dropping the term (#149).

## [4.25.0] - 2026-12-10

### Added
- `ReactionSolverStats.node_positivity_rejected` reports the subset of
  `node_rejected` ROS3 attempts rejected for violating a `'raise'` species
  positivity floor (#147).

### Changed
- Both `batched_stiff` ROS3 backends (NumPy and compiled) reject error-accepted
  trials that take a `'raise'` species with a positive negative tolerance from
  `y >= 0` below `-tolerance` and retry at `0.45 * h`. Species starting below
  zero are unguarded so genuine crossings still raise
  `NegativeConcentrationError`. Runs without `'raise'` species, with
  `negative_tol=0.0`, or with zero positivity rejections remain bitwise
  identical to 4.24.1 (#147).

## [4.24.1] - 2026-12-08

### Changed
- Streaming and batched steps spend less time outside the reaction kernel:
  packed reaction parameters are reused while constants are unchanged, flux
  totals and boundary pins avoid redundant NumPy calls, and imported states
  compute acid fractions once. Results are bitwise identical to 4.24.0 (#145).

## [4.24.0] - 2026-12-07

### Added
- `ph_coupling='implicit'` solves the charge balance inside every
  `batched_stiff` reaction evaluation with exact implicit-function
  derivatives in the NumPy and compiled ROS3 backends (#143).

## [4.23.0] - 2026-12-06

### Added
- `Column.from_grid()` accepts explicit node depths. `stretched_grid()`
  builds a grid refined near the top, with an optional constant-spacing
  layer. Columns expose read-only `spacings` and `control_volumes`. (#141)
- `NumericalCheck.spacing_range` and the `stretch_ratio` accuracy item
  describe the spacing of explicit grids. (#141)

### Changed
- Column streaming checkpoints use grid-locked schema 3. Restoring a 4.22
  checkpoint raises a version-specific error that directs callers to re-run
  spin-up with the current version. (#141)
- Species named `from_grid`, `spacings`, or `control_volumes` trigger the
  model attribute shadow warning. Access them through `column.species[name]`.
  (#141)

## [4.22.1] - 2026-12-06

### Changed
- The compiled ROS3 backend uses guarded static sparse LU for supported
  topologies. The Vansjø workload runs about 3.3 times as fast. If a check fails,
  the backend recomputes the attempt with dense partial-pivoting LU. Work
  counters include the repeated work, and compiled kernels use cache schema 2.
  (#139)

## [4.22.0] - 2026-12-05

### Added
- `Batch.add_reaction()` and `Column.add_reaction()` derive stoichiometric
  contributions from chemical equations or signed coefficient mappings.
  Column reactions can declare a rate per phase volume or species carrier.
  (#102)
- `reaction_table()` returns a `ReactionTable` with declared reactions and
  balances before phase conversion. Exported xarray reaction rates include
  an `equation` attribute. (#102)
- `porousmedialab.kinetics.monod()` and `inhibition()` build rate expression
  strings. (#102)

## [4.21.0] - 2026-12-05

### Added
- `Calibrator.run(method='least_squares')` fits sigma-weighted residuals with
  `scipy.optimize.least_squares` within the `add_parameter` bounds. (#101)
- `add_measurement(..., sigma=...)` weights residuals by measurement
  uncertainty. (#101)
- `Calibrator.uncertainty()` returns standard errors, confidence intervals,
  covariance and correlations as `ParameterUncertainty`. A
  `CalibrationWarning` names parameters the data cannot identify or that sit
  at a bound. (#101)
- `Calibrator.sensitivity()` returns normalized local sensitivities
  `d ln y / d ln p` per measured series as `ParameterSensitivity`, with a bar
  plot. (#101)

## [4.20.0] - 2026-12-05

### Added
- `model.to_xarray()` returns stored concentrations, acid-base diagnostics and
  estimated rates as an `xarray.Dataset` with a `time` coordinate, `x` for
  columns, `cell` for batches with multiple cells, and declared units and
  constants as attributes. (#100)
- `model.to_dataframe(species=None, *, x=None, time=None)` returns stored
  concentrations as a long `pandas.DataFrame`. The selectors use the nearest
  grid nodes, and the table reports the coordinates used. (#100)
- The optional `porousmedialab[export]` extra installs xarray. (#100)

### Changed
- The guides document `concentration`, `rates` and `estimated_rates` as
  public result fields and `AL`, `AR`, `AL_lu`, `B` and `_`-prefixed fields
  as internal. Registering a species named `to_xarray` or `to_dataframe`
  warns of the attribute conflict. (#100)

## [4.19.0] - 2026-12-05

### Added
- Declare `units=dict(length=..., time=..., concentration=...)` on `Column`
  or `units=dict(time=..., concentration=...)` on `Batch`. The read-only
  `model.units` mapping supplies labels for plots, `check()` and
  `mass_balance()` and `units_*` attributes for saved HDF5 results. (#99)
- `model.convert(value, from_unit, to_unit=None)` and
  `porousmedialab.units.convert()` convert between common length, time,
  amount, mass and volume units using exact rational factors. A year is
  365.25 days. (#99)
- `porousmedialab.saver.load_units_from_hdf5()` reads saved unit
  declarations. (#99)

### Changed
- Registering a species named `units` or `convert` warns of the attribute
  conflict. Use `species[...]` to access that species. (#99)

## [4.18.0] - 2026-12-05

### Added
- `Column(..., porosity=...)` takes a scalar, a length-`N` array or a callable
  of depth. `column.porosity` is read-only. (#95)
- `Column.add_species(name, *, D, init_conc, phase='aqueous', top=..., bottom=...)`
  keyword form. `phase='aqueous'` uses the porosity and `phase='solid'` uses
  `1 - porosity`. You can still supply an explicit `theta`. (#95)
- Boundary-condition objects `Fixed`, `Flux`, `TotalFlux` and `NoFlux`.
  Omitted sides default to `NoFlux()`, a zero diffusive flux. `set_boundary()`
  accepts the same objects. (#95)

### Changed
- Passing `phase=` with `theta=` raises `ValueError` when the column has a
  porosity and `theta` differs from that phase's volume fraction. Combining a
  boundary object with `bc_*` arguments raises `ValueError`. The two forms
  give bit-identical numerical results for equivalent declarations. (#95)

## [4.17.0] - 2026-12-05

### Added
- `solve()`, `step()`, `check()` and `reaction_backend.prepare()` check every
  `rates`, `dcdt` and `functions` entry before the first step. Unknown names,
  syntax errors, rates used before their definition and names the selected
  `ode_method` cannot evaluate raise `ExpressionError`, a `ValueError` that
  states the entry, the expression, the column and the closest known names. (#94)
- `UnusedNameWarning`, a `UserWarning`, lists rates and constants that no
  expression uses when the set changes. `NumericalCheck` reports them in
  `unused_rates` and `unused_constants`. (#94)

### Changed
- Invalid expressions raise `ExpressionError` before integration instead of
  `NameError`, `UnboundLocalError`, `KeyError` or `SyntaxError` during it.
  Valid models give bit-identical results. (#94)
- `check()` raises `ExpressionError` for an invalid expression instead of
  reporting the error in the reaction item note. `set_state()` raises it when
  a warm checkpoint meets expressions that the model's `ode_method` cannot
  evaluate. (#94)

## [4.16.0] - 2026-12-05

### Added
- `check()` reports transport guidelines and explicit reaction stability
  limits for the initial or committed state. (#93)
- `mass_balance()` reports inventories and discrete transport, reaction,
  clamp and equilibrium exchanges for completed steps. (#93)

### Changed
- Column transport warnings suggest a grid spacing for excessive Peclet
  numbers. History solves warn when the explicit reaction check fails. (#93)
- `NumericalInstabilityError` exposes the failure location, time and estimated
  stability limits when available. (#93)

## [4.15.0] - 2026-12-05

### Added
- Opt-in compiled ROS3 reactions for `batched_stiff` via the `fast` extra.
  Select the backend with `reaction_backend='compiled'` and set
  `reaction_threads` to parallelize across independent nodes. (#105)
- Backend routing and fallback diagnostics in `ReactionSolverStats`.
- `porousmedialab.reaction_backend` provides `available()`, `engine_info()`,
  and `prepare()` to inspect and warm the optional engine. Engine fallback
  emits `ReactionBackendWarning`, a subclass of `ReactionFallbackWarning`.

## [4.14.0]

### Added
- Theta-method transport: `time_weight` (0.5 Crank-Nicolson to 1.0 backward
  Euler) and `advection` (`'central'`, `'upwind'`, `'auto'`) on `Column` and
  `add_species`. The same weight applies to boundary rows, flux budgets,
  time-dependent boundaries and nonlocal exchange. Defaults reproduce
  4.13.0. (#111)

### Changed
- `TransportStabilityWarning` names the time scheme for non-default schemes.
  The nonlocal exchange hint suggests `time_weight=1.0`.

## [4.13.0] - 2026-12-04

### Added
- Column can model implicit nonlocal pore-water exchange (bioirrigation)
  with a depth-dependent exchange rate and a time-dependent reference
  concentration. The outward-positive amounts are available in
  `StepReport.nonlocal_` and `Column.nonlocal_exchange()`. (#107)

### Changed
- Species named `add_nonlocal_exchange` or `nonlocal_exchange` emit the
  existing attribute-shadow warning. Access them through `model.species`.

## [4.12.0] - 2026-12-04

### Added
- Column boundary values accept callables and linear interpolation tables.
  Transport evaluates both ends of each step and records the resulting
  exchange in the boundary budget. (#98)
- `Column.set_boundary()` accepts value-only updates and scheduled changes
  of boundary kind in history and streaming models. Value changes reuse LU
  factors. (#98)

### Changed
- Freeze-Thaw uses two-level thermal forcing and scheduled gas exchange.
  The former manual loop lagged the thermal boundary forcing by one step.
- A species named `set_boundary` emits the existing attribute-shadow
  warning. Access it through `model.species`.

## [4.11.0] - 2026-12-03

### Added
- `Lab.add_rate(..., per=...)`, the read-only `rate_basis` view, and
  `effective_dcdt()` support phase-aware reaction terms without modifying
  user derivatives. Plain rate assignments keep their original units. (#96)
- `Column.add_species(..., phase=..., density=...)` supports shared phase
  fractions and mass-basis solids, with capacity-weighted transport,
  partitioning, inventories, and streaming amounts. (#96)

### Changed
- Calcite-Gypsum precipitation and Freeze-Thaw use declared rate bases for
  phase conversions while preserving the original numerical results.
- Species named `add_rate`, `rate_basis`, or `effective_dcdt` emit the
  existing attribute-shadow warning. Access them through `model.species`.

## [4.10.0] - 2026-12-03

### Added
- `Column.add_species(..., mobile=False)` declares immobile species that
  participate in reactions and equilibria without diffusion or advection. (#97)

### Changed
- Zero diffusivity errors for transported species point to `mobile=False`.

## [4.9.0] - 2026-12-03

### Added
- Streaming `Batch` and `Column` steps with caller-selected widths, a two-slot
  state window, and `StepReport` inventory and exchange amounts. (#106)
- Checkpoints via `get_state()` and `set_state()`, physical profile import
  and export via `set_state(mapping)` and `state`, and automatic step rollback.
- Depth-dependent diffusivity, conservative harmonic face conductance,
  `Column.update_diffusion()`, and a bounded per-species streaming LU cache.

### Changed
- Column diffusivity validation rejects boolean inputs, uses one error for invalid
  scalars and arrays, and requires positive, finite diffusive face conductance.

The model attributes `step`, `state`, `get_state`, `set_state`,
`current_time`, `step_index`, `streaming`, and `update_diffusion` can shadow
species of the same name. Access those species through `species[name]`.
The report's nonlocal exchange field is spelled `nonlocal_`.

## [4.8.0] - 2026-12-03

### Added
- Model and per-species concentration policies with a configurable negative
  tolerance, stage-specific `NegativeConcentrationError`, and reaction clamp
  counts exposed by `Lab.clamp_count`. (#110)

## [4.7.0] - 2026-12-03

### Added
- `Batch(N=...)` simulates independent reaction cells with per-cell profiles,
  equilibrium, and zero-based cell selection in plots and calibration. (#109)
- `Lab.set_constants()` atomically updates scalar, per-cell, and acid-base
  constants between integration steps. (#109)

### Fixed
- Constant changes between manual steps take effect on both SciPy reaction
  routes. Deep-copied SciPy models use their own constant arrays. (#109)

### Changed
- Lab-generated legacy reaction source reads numeric constants at runtime.
  Rate reconstruction warns when it uses current constants for a run with
  constant updates. (#109)

## [4.6.0] - 2026-12-03

### Added
- Acid-base speciation on transported totals, with optional per-node pKa and
  pKw, molar concentration conversion, read-only ions, and a signed background
  charge tracer. Speciation and water diagnostics are available in rate
  expressions, and runtime updates refresh equilibrium for the current
  profiles. (#108)

## [4.5.0] - 2026-12-03

### Added
- `Column` and `Batch` support the opt-in `batched_stiff` reaction solver
  with per-node adaptive ROS3 steps, generated analytical Jacobians, and
  cumulative reaction work and clipping diagnostics. (#104)

## [4.4.1] - 2026-12-02

### Fixed
- Account for Dirichlet changes staged before the first column step from the
  initial acid-base equilibrium profile, keeping inventory and boundary flux
  in balance. (#117)

## [4.4.0] - 2026-12-01

### Added
- `Column.set_water_flow` couples selected aqueous species to time-dependent
  Richards storage and Darcy flux. Bound species support central and upwind
  advection, an inflow concentration boundary, and storage-weighted inventory
  and boundary exchange. (#82)

## [4.3.0] - 2026-12-01

### Added
- `Column.inventory` returns the areal inventory at stored times and
  `Column.boundary_flux` reports realised total, advective and diffusive
  boundary exchange from the transport half-cell budget, including
  Dirichlet re-pins. The Freeze-Thaw example plots the realised CO₂ flux. (#91)

## [4.2.1] - 2026-12-01

### Fixed
- Restored the themed documentation home page and corrected guide
  examples and solver documentation. (#72)
- Corrected the sediment model's reaction balances and solid deposition
  boundaries. Updated the runnable tutorial and its concentration plots. (#72)
- Restored the methanogenesis CO₂ term in the Roden calibration example
  and removed the unused calibration parameter. (#72)
- Corrected the analytical notebook's absolute error check, removed unused
  plotting imports, and simplified the Watson iron and manganese plot. (#72)
- Documented Jupyter installation and restored the v2.1.1 release history. (#72)

## [4.2.0] - 2026-12-01

### Added
- `analytical_solutions.ogata_banks` computes the semi-infinite transport
  solution without overflow from the exponential and error-function product.
  The three comparison demos return a `Comparison` and accept `plot=False`. (#71)

### Changed
- Physics tests check exact solutions, conserved inventories, pulse moments,
  and convergence rates. (#71)
- ODE benchmarks report median timings and compare the two SciPy methods'
  concentration histories. Coupled benchmarks use positive diffusivities
  for every species, and CI runs the three quick benchmarks. (#71)

### Fixed
- Importing `analytical_solutions` preserves the active Matplotlib style. (#71)

## [4.1.0] - 2026-12-01

### Added
- `desolver.transport_diagnostics(...)` returns `TransportDiagnostics` with
  face and boundary Peclet numbers, the Courant number, and the effective
  Fourier number. `TransportDiagnostics.loses_positivity` is set when the
  implicit matrix fails the nonsingular M-matrix check. Passing the check
  guarantees a nonnegative implicit solution for a nonnegative right-hand side
  up to roundoff.
  `TransportStabilityWarning` also reports anti-diffusive boundary growth
  risk, which can occur while the implicit solve preserves positivity. (#65)

### Changed
- `Column.change_boundary_conditions(..., verbose=False)` is quiet by default.
  Set `verbose=True` to print boundary changes. After directly editing a
  species' `theta`, `D` or `w`, call `template_AL_AR(element)` and
  `update_matrices_due_to_bc(element, i)` to refresh its matrices and RHS.
  `template_AL_AR(element)` clears `species['B']` until the RHS is refreshed. (#65)
- `desolver.create_template_AL_AR` and `desolver.transport_diagnostics` reject
  nonfinite `dx`, `adv_coef` and `dt`, and require scalar `dt`. (#65)
- `Column.add_species` registers a transported species only after its transport
  matrices have been assembled and factorized successfully. (#65)
- Compatible CSR transport steps reuse and overwrite `species['B']` in
  place. Copy the array to keep a snapshot. (#65)

### Fixed
- Remove the diffusion time-step warning for Crank-Nicolson. The effective
  Fourier number remains available to assess the explicit diagonal. (#65)
- Validate transport boundary kinds before applying boundary changes. (#65)

### Performance
- Reuse the transport factorization for boundary value and alias changes.
  Reuse a right-hand-side buffer for compatible CSR products and avoid
  redundant right-hand-side builds during coupled steps. (#65)

## [4.0.0] - 2026-11-30

### Added
- Boundary type `'danckwerts'` (alias `'total_flux'`,
  `BoundaryConditionType.DANCKWERTS`) prescribes total inward flux, including
  diffusion and advection. A value of zero closes the boundary. With this type
  at both ends, transport changes bulk mass by `dt` times the sum of the two
  prescribed fluxes, to round-off.
- `Batch`, `Column` and `Lab` accept keyword-only `rtol`, `atol`, `scipy_method`
  and `non_negative_rates`. These settings can also be assigned after construction.
  The SciPy reaction solvers use `rtol=1e-3` and `atol=1e-6` by default.
  `ode_method='scipy'` supports `'LSODA'` (default), `'BDF'`, `'Radau'`,
  `'RK45'`, `'RK23'` and `'DOP853'`. `'scipy_sequential'` supports only
  `'LSODA'`. Set `non_negative_rates=False` to keep signed rates in all
  solvers and in `reconstruct_rates()` for reversible reactions.
  The settings `rtol`, `atol`, `scipy_method` and `non_negative_rates` take
  precedence over same-named species in attribute lookup, so access those
  species through `species[...]`.
- `desolver.ode_integrate` accepts `non_negative_rates`. `desolver.create_solver`
  accepts `rtol` and `atol`. `desolver.ode_integrate_vectorized` accepts
  `rtol`, `atol` and `jac_sparsity`.
- `desolver.create_vectorized_ode_function` accepts a keyword-only
  `layout='point'` that orders the state as `(N, S)`.
  `desolver.ode_integrate_vectorized` accepts keyword-only `lband` and `uband`
  for LSODA. The defaults keep the previous behavior.
- `Batch` and `Column` accept a `tstart` keyword. The package root exports
  `Batch`, `Column`, `Calibrator`, and `__version__`.
- `Calibrator.run(metric_fun=...)` accepts a custom error metric.
  `blackbox.search` and `blackbox.latin` accept a reproducible `seed`.
- `RichardsModel` accepts non-uniform grids and arrays of output times. It
  records interval-averaged face fluxes `q`, solver `stats`, `water_storage()`,
  `zFaces`, and `dzCell`.
- `RichardsModel.to_column(column)` returns water content, total storage, and
  downward Darcy flux on the column grid. `ColumnWaterFlow.balance_residual()`
  checks the discrete water balance.
- `vg.storageFun` evaluates total water storage, the antiderivative of
  `vg.CFun`. `RichardsConvergenceError` reports substep failures.
- `Column(splitting='strang')` integrates the reactions over half steps
  before and after each transport step. Transport with kinetics is then
  second order in time. Coupling through Henry or acid-base equilibrium
  stays first order. The default `'lie'` keeps one reaction step.
  Boundary values assigned directly to a species take effect one step
  earlier under `'strang'` than under `'lie'`. With `'strang'`, the
  `'rk4'` and `'butcher5'` solvers store the mean of the two half-step
  rates in `rates` and `estimated_rates`.
- `add_partition_equilibrium` and `henry_equilibrium` accept a keyword-only
  `gas_water_ratio` for `Batch`: the volume of the gas or sorbed phase per
  volume of water. `equilibriumsolver.solve_partition_equilibrium`
  partitions two phases with given volume fractions.

### Fixed
- Calibration scores matched observation pairs at every registered depth,
  assigns a finite penalty for solver failures during optimization, and
  re-solves with the optimizer's returned parameters before reporting.
- Black-box search handles zero objective values, small sample sizes, and
  singular fits. It bounds optimizer retries and reuses the batch executor.
- Column simulations preserve the initial pH profile at the first time step.
- Henry and partition equilibria conserve the bulk mass
  `theta_aq*C_aq + theta_gas*C_gas`. `Column` takes the volume fractions from
  species `theta`. Results change where the two `theta` differ.
- `Column` stores species with `int_transport=False` at every time step.
  Henry and acid-base steps previously read zeros for these species in
  columns with and without reactions.
- `Column.change_boundary_conditions` no longer overwrites the boundary
  values of the previous stored time step.
- `phcalc` accepts NumPy scalars and zero-dimensional arrays as scalar inputs.
- The pH solver accounts for trace charged species in solutions dominated by
  neutral species, such as concentrated weak bases and zwitterions.
- The pH solver respects coarse absolute tolerances without stopping early on
  a small Newton step far from charge balance.
- `RichardsModel.solve()` conserves water with a mixed-form backward-Euler
  finite-volume scheme and adaptive Newton substeps. Storage changes by the
  net boundary inflow for both zero and positive specific storage.
- The solver uses the true cell widths on non-uniform grids and the mean
  conductivity of the adjacent cell and prescribed head on pressure-head faces.
- A run that fails to converge raises `RichardsConvergenceError` before
  publishing results.
- Resolve reaction function dependencies in all ODE solvers and during rate
  reconstruction. Both SciPy solvers support depth-varying NumPy constants.
- Match the vectorized SciPy tolerances and concentration bounds in the
  sequential solver. Incomplete steps now raise an error.
- **Mass-conservative diffusion for depth-varying `theta`.** The transport
  matrices now use a finite-volume Crank-Nicolson discretization of
  `d(theta*C)/dt = d/dx(theta*D*dC/dx - theta*w*C)` with harmonic-mean face
  porosity and half-cell boundary control volumes. The old diffusion rows
  evaluated `d^2(theta*D*C)/dx^2`, which caused uniform profiles to drift and
  could create bulk mass where `theta` varied near a boundary. With `w = 0`,
  zero-flux boundaries preserve uniform profiles and trapezoidal bulk mass to
  round-off. With zero advection and flux conditions at both ends, bulk mass
  changes by the time-integrated sum of the boundary fluxes. Transport
  results can change for non-uniform `theta`.
  The diffusion discretization retains bit-for-bit parity for constant
  `theta`. `theta[i]` gives the porosity of the control volume around node
  `i`. A step between two nodes represents a material interface halfway
  between them.
- **Advection at flux boundaries.** The half-cell balance includes advection
  through the inner face and, for `'flux'`/`'neumann'`, through the boundary.
  The prescribed diffusive flux contributes with the same inward-positive
  sign at either boundary, including at cell Péclet numbers above two.
  The spatial discretization is second order when `theta*w` varies smoothly
  at the boundary.
- Models without named rates support `save_results_in_hdf5()` and
  `reconstruct_rates()` with every `ode_method`. Result files always contain
  the `estimated_rates`, `rates`, and `parameters` groups, including empty
  groups.
- Batch rate reconstruction and HDF5 export evaluate rates that use `TIME`
  on the model time grid. `solve()` also clears `TIME` from `dcdt` and `profiles`.
- Models using `rk4` or `butcher5` can run `solve()` again after
  `reconstruct_rates()` or `save_results_in_hdf5()`. These re-runs previously
  raised `IndexError`.
- `Column.add_species()` accepts `None` boundary types for species with
  `int_transport=False`. For transported species, a `None` type raises
  `InvalidBoundaryConditionError`.
- `Column` integrates direct `dcdt` expressions in models without named rates.
  These models previously returned the transport-only solution. The `rk4` and
  `butcher5` solvers now accept species names in `dcdt`.

### Changed
- **Breaking (SemVer major).** Metric formulas, species registration rules,
  calibration validation, the default random stream, HDF5 string loading,
  the `Column` equilibrium ordering, advective transport at flux boundaries,
  and the `Column` boundary flux estimates change as described below.
- **Advective transport at flux boundaries.** With any nonzero velocity,
  nonzero `'flux'`/`'neumann'` values at either boundary produce different
  results. Earlier releases scaled the forcing by `1 - w*dx/(2D)`, reversing
  its sign when `w*dx/D > 2`. Results also change at Neumann boundaries
  where `theta*w` varies with depth. A `'flux'`/`'neumann'` inlet (top
  `w > 0` or bottom `w < 0`) can cause spurious growth at cell Péclet numbers
  `Pe = |w|*dx/D > 2` with a Dirichlet or closed outlet. Use `'danckwerts'`
  for inlets and to prescribe total deposition. Zero-advection and
  two-Dirichlet runs retain bit-for-bit parity with the previous treatment.
- **Column equilibrium ordering:** `Column` applies Henry partitioning
  followed by acid-base speciation after the reaction step, as in `Batch`.
  Stored results change for columns that combine reactions with either
  equilibrium. Stored values at Dirichlet nodes also change for Henry pairs
  in reaction-free columns. For species in either equilibrium, transport
  enforces the prescribed Dirichlet values, and storage records the resulting
  equilibrium concentrations. Reaction integration passes the reacted
  boundary concentrations to the next equilibrium step. The initial Strang
  half step applies acid-base speciation and defers Henry partitioning until
  after the first transport step. An invalid Henry constant raises
  `ValueError` when the equilibrium is registered.
- **Column flux estimates:** `estimate_flux_at_top` and
  `estimate_flux_at_bottom` evaluate a one-sided derivative at the boundary
  node and use it in the outward diffusive plus advective flux, with `theta`
  and `w` taken at that node. Previously the methods differentiated `theta*C`
  and orders 2 to 4 evaluated the derivative one node inside the column.
  Results change for profiles with curvature near the boundary and for
  depth-varying `theta`. Positive values still leave the column. `order` must
  be an integer from 1 to 4.
  Booleans and floats raise `ValueError`. A grid with fewer than `order + 1`
  nodes raises `ValueError` instead of `IndexError`, and a grid with exactly
  `order + 1` nodes is now accepted. An array `w` uses its boundary value.
  The estimate uses stored profiles after reactions and equilibrium and can
  differ from the flux through the boundary during transport. With kinetic
  reactions, reduce `dt` along with `dx` to limit the splitting error.
- **HDF5 string loading:** `saver.load_dict_from_hdf5()` returns `str` for
  UTF-8 string datasets, such as the `rates` and `parameters` entries of
  result files. Previously it returned `bytes` under h5py 3. Remove
  `.decode()` calls on these values. Byte strings and numbers load as before.
- **Metric values:** `percentage_deviation` returns the mean absolute relative
  error multiplied by 100. Previously it returned the sum of relative errors
  as a fraction. For a nonempty series, the old result equals the new result
  multiplied by the count of valid pairs and divided by 100. An empty series
  now raises `ValueError`. `apb` divides by `sum(abs(observed))`, which changes
  results for signed observations. All metrics accept array-like inputs. They
  flatten both series, raise `ValueError` on unequal lengths, and drop pairs
  containing a NaN.
- **Calibration:** `Calibrator.measurements[name]` holds the most recently
  registered depth for each species. Read other depths with
  `Calibrator.measurements[name, depth]`. Mismatched measurement and timestamp
  lengths, series without matching times, and non-finite metric totals raise
  `ValueError`. A failed solve at the returned optimum propagates its error.
- **Black-box search:** Invalid search settings, malformed or non-finite
  bounds, non-finite or non-scalar objective values, and objective values
  that overflow normalization raise `ValueError`. Latin sampling rejects
  nonpositive dimensions and RBF fitting rejects malformed sample arrays.
  With `seed=None`, resetting `np.random.seed` still reproduces results within
  this release. The switch to NumPy's `Generator` changes the sequence
  produced from the same seed compared with earlier releases.
- **Species registration:** Duplicate names, invalid Python identifiers,
  keywords, leading underscores, and reserved solver names such as `len`,
  `range`, and `TIME` raise `ValueError`. Names that collide with model
  attributes issue a warning. Use `model.species[name]` to access those
  species. Batch expressions can still use the solver's `TIME` variable.
  Acid-base setup manages its own `pH` species.
- `System.pHsolve` now defaults to `method=None` and `tol=None`. This selects
  a bracketed charge-balance root solver with an absolute pH tolerance of
  `1e-12`. Column simulations solve pH across all nodes together. Stored pH
  values can change as a result.
- `Lab.add_acid` raises `ValueError` for invalid or descending pKa values, a
  pKa array with more than one dimension, or a species list that does not have
  one name per protonation state.
- `Acid.Ka` and `Acid.pKa` are read-only arrays. Reassign either property to
  update the dissociation constants and refresh the speciation cache.
- `Acid.charge` is a read-only float array of species charges, from most to
  least protonated. Set the charge when creating the `Acid`. Reassigning it
  raises `AttributeError`.
- `Acid` raises `ValueError` when the charge is not a finite scalar, when Ka
  values are not finite and positive, or when pKa values do not convert to
  finite, positive Ka values.
- The default `System.pHsolve` raises `ValueError` for non-finite species
  concentrations, negative acid concentrations, a `tol` that is not positive
  and finite, or total solute charge bounds that overflow or are not finite.
  Simulations raise `NumericalInstabilityError` with the time index for
  non-finite totals or charge bounds, and warn when a negative acid total is
  treated as zero in the pH charge balance.
- An unsuccessful SciPy minimizer selected with `method=` reports its failure
  message, previously printed, as a `RuntimeWarning`.
- After `Batch.solve` or `Column.solve`, `acid_base_system.pHsolution` holds
  the final time step's result for the last node. Its `x` and `fun` are that
  node's pH and absolute charge imbalance, while `nit` and `success` describe
  the solve across all nodes. Earlier time steps do not update it.
  `acid_base_system.pH` and the species `conc` values hold the last node's pH
  and totals after every time step.
- The changes to numerical output and error behavior warrant a major release
  under the project's versioning practice.
- **Breaking (SemVer major).** `RichardsModel` returns different heads from
  earlier releases. The solver is first order in time and defaults to
  `time_tol=1e-5`. Pin the previous release for identical legacy output.
- The solver supports saturated cells with `Ss=0`. A fully saturated column
  with `Ss=0` requires a pressure-head boundary.
- Invalid elevations, times, initial heads, boundary values, and array-valued
  soil parameters raise `ValueError`. The solver accepts any consistent
  length and time units. The bundled soil presets use metres and days.
- `create_template_AL_AR` now raises `ValueError` for negative or nonfinite
  porosity, a porosity shape other than `(N,)`, `N < 2` or a non-integer `N`,
  and non-scalar or nonfinite diffusion coefficients. The porosity array is
  converted to float64 before assembly. `Column.add_species` still accepts
  scalar `theta` and surfaces the validation errors for invalid
  transport inputs. The fix changes simulation output and error behavior for
  affected inputs.
- With `ode_method='scipy'`, the reaction state of `Column` is point-major and
  LSODA uses a banded Jacobian with bandwidth `S - 1`. Expressions in `rates`,
  `dcdt` and `functions` must be pointwise. Indexing or reducing over depth,
  such as `A[0]` or `np.sum(A)`, is not supported and can make stiff steps
  slower. Stiff results can differ from earlier releases within the solver
  tolerances (`rtol=1e-3`, `atol=1e-6` by default). Non-stiff runs and `Batch` results
  are unchanged.
- `Lab.dynamic_functions` holds the ODE functions of the active `ode_method`
  only. `'dydt_vectorized_str'` contains the point-major source.

### Performance
- A stiff `Column` reaction step evaluates the rates at most `2 * S - 1` times per
  Jacobian instead of `N * S` times. One step of the `Column - Sediment`
  example (`N=126`, 19 species) takes 0.13 s instead of 7.3 s.
- `solve()` compiles only the ODE function of the active `ode_method`.

### Deprecated
- Explicit `method=` in `System.pHsolve` still selects a SciPy minimizer.
  `guess_est=True` has no effect with the default root finder.

## [3.0.0] - 2026-06-15

### Fixed
- **Restored 4th/5th-order accuracy of the `rk4` and `butcher5` ODE solvers.** A
  spurious second `* dt` in the Runge-Kutta stage offset (`_sum_k`) had silently
  collapsed both explicit solvers to first-order (Euler) accuracy. Output from
  `ode_method='rk4'` and `'butcher5'` now changes (improves); the default
  `ode_method='scipy'` reaction path was unaffected by this particular bug. A new
  reference-free convergence-order test locks the corrected order in. Users who
  tuned `dt` to the old behavior can increase `dt` for equivalent accuracy, or
  pin `porousmedialab<3` for byte-identical legacy runs.
- `reconstruct_rates()` / `save_results_in_hdf5()` no longer raise when a model
  mixes a constant-only (zero-order) rate with a species-dependent rate; rates
  are broadcast to the spatial shape before stacking.
- `Column.load_initial_conditions()` no longer raises for models containing a
  no-transport / `D=0` species (e.g. pH or an immobile species); transport
  matrices are only rebuilt for transported species.
- `pHsolve()` now honors its `method` argument instead of always using
  `Nelder-Mead`; the pH depth-scan now falls back to a full solve when the local
  `+/-0.1` window edge is hit, so steep pH gradients between depths are resolved
  correctly.
- `Acid` now accepts `pKa=0.0` and array inputs (previously rejected by an
  ambiguous truthiness check).

### Changed
- **Unified negative-value clipping across all ODE paths via a per-species
  `allow_negative` flag.** Previously only the `rk4` path exempted `Temperature`
  from the non-negativity floor, while the default `scipy` path silently clipped
  any legitimately-negative variable to `1e-16`. `Batch.add_species` and
  `Column.add_species` now accept `allow_negative=False`; the name `'Temperature'`
  is auto-enrolled for backward compatibility. This changes the default `scipy`
  path output only for signed variables.
- Accessing an unknown attribute/species on a `Batch`/`Column` now raises
  `AttributeError` instead of `KeyError`, so typos surface clearly and `hasattr`
  behaves correctly.
- `solve_henry_law` now rejects any non-positive Henry's constant (`HenryC <= 0`),
  not only `-1`; non-positive constants are unphysical.
- `metrics.rsquared` now raises `ValueError` on zero-variance observations
  (delegating to the local `coefficient_of_determination`), where the previous
  scikit-learn-backed implementation returned `0`/`NaN`.
- The acid-base pH solver now warm-starts from the previous timestep; solver
  strategy and tolerance-visible pH output may differ slightly from 2.2.0.
- Bumped to **3.0.0** (SemVer): the changes above alter simulation output or
  error behavior for the affected solver/variable/input combinations.

### Removed
- **scikit-learn is no longer a runtime dependency.** `metrics.rsquared` is now a
  thin wrapper over the existing pure-NumPy `coefficient_of_determination`.

## [2.2.0] - 2026-06-03

### Changed
- Behavior-preserving structural refactor of the core solver and class contracts (ODE integration output is bit-for-bit identical):
  - Replaced string-based boundary-condition handling in `desolver.py` with a `BoundaryConditionType` enum (public string API and constant/flux aliases preserved)
  - Decomposed `ode_integrate` into focused module-level helpers (`_k_loop`, `_rk4_step`, `_butcher5_step`)
  - De-duplicated `Column` top/bottom flux estimators and unified `Batch`/`Column` acid-base concentration updates into `Lab`
  - Moved `Batch`/`Column` plotter aliases into mixins in `plotting_mixins.py`

### Removed
- Dead `element.py` module and legacy Python 2 compatibility code

### Tests
- Characterization, golden-value, and contract tests added alongside the refactor (test suite now 389 passing)

## [2.1.1] - 2026-05-06

### Added
- GitHub Pages documentation site with a quickstart, Batch and Column guides,
  and the Roden and sediment diagenesis tutorials.
- `ode_method` selection for `Batch` and `numexpr_threads` for `Column`.
- Custom output paths for `save_results_in_hdf5(filename)`,
  `Column.save_final_profiles(directory)` and
  `Column.load_initial_conditions(directory)`.
- Input validation for the transport solver, metrics and Henry equilibrium,
  missing or unknown `dcdt` species, and uniform time and space grids.
- A warning when the diffusion time-step coefficient exceeds 0.25.
- `NumericalInstabilityError` on floating-point failures in place of
  `sys.exit()`.

### Fixed
- Butcher5 stage unpacking, ODE derivative ordering and rejection of unknown
  ODE solver names.
- Calibration comparisons at the measured depth, `percentage_deviation`,
  and `coefficient_of_determination`.
- NumPy 2 compatibility in `blackbox` by using `math.factorial`.
- Global namespace pollution when compiling rate functions in `lab.py`.
- Flux estimator `order` validation and mutable boundary defaults in
  `RichardsModel`.
- The plotter's `resoluion` typo and duplicate plot calls.

### Removed
- `sensitivity.py` stubs, the unfinished implicit ODE solver and broken
  `PlotProps`.
- Compiled Python 3.5 binaries in `lib/` and the obsolete `install.sh`,
  `upload_pypi.sh` and `с_setup.py` scripts.

### Performance
- `Calibrator` accumulates values in lists before converting to arrays.

### Tests
- Added coverage for input validation, 28 blackbox tests and 9 integration
  tests for conservation, analytical kinetics, transport and convergence.

## [2.1.0] - 2026-01-30

### Added
- `create_vectorized_rate_function()` for 45x faster rate reconstruction
- Performance optimization benchmark at `benchmarks/benchmark_optimizations.py`

### Performance
- Enabled numexpr multi-threading for parallel rate expression evaluation
- Vectorized `reconstruct_rates()` method for 45x speedup
- Pre-allocated arrays in hot loops to reduce memory allocation overhead
- Overall 2.4x performance improvement for typical simulations

## [2.0.0] - 2026-01-30

### Added
- Vectorized ODE solver for 6-60x faster reaction integration
- `ode_integrate_vectorized()` function using `scipy.integrate.solve_ivp`
- `create_vectorized_ode_function()` for generating vectorized ODE functions
- `ODESolverError` exception for better error handling when solver fails
- Benchmark script at `benchmarks/benchmark_ode_solver.py`
- Comprehensive test suite with 262 tests
- Poetry for dependency management
- GitHub Actions CI workflow

### Changed
- Default `ode_method='scipy'` now uses vectorized solver (LSODA method)
- Improved error messages for ODE solver failures
- Modernized codebase for Python 3.10+ and NumPy 2.0

### Fixed
- Critical numerical bugs in ODE integration
- Single rate case handling in `reconstruct_rates()`

### Backward Compatibility
- Use `ode_method='scipy_sequential'` to restore previous sequential behavior
- All existing APIs remain unchanged

## [1.5.1] - 2026-01-30

### Added
- Poetry support for dependency management
- GitHub Actions CI workflow
- Comprehensive test coverage

### Fixed
- Python 3 / NumPy 2.0 compatibility issues
- Critical numerical bugs

## [1.4.2] - 2020-07-02

### Fixed
- Float to int cast bug

### Changed
- Updated Column example
- Updated examples

## [1.4.1] - 2019-10-09

### Changed
- Method now respects the boundaries
- Version bump and changelog

## [1.3.7] - 2019-09-06

### Added
- Saving results in HDF5 format

## [1.3.6] - 2019-09-04

### Fixed
- Floating point error in Calibrator when finding intersection index

## [1.3.5] - 2019-06-28

### Added
- Saving final concentrations with X coordinates
- Interpolation when loading on different X grid

## Earlier Versions

See [git history](https://github.com/biogeochemistry/PorousMediaLab/commits/master) for changes prior to v1.3.5.
