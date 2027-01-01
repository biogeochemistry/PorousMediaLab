# Solvers and Numerical Engines

PorousMediaLab provides multiple ODE/DAE solvers to match problem stiffness, coupling strength, and performance targets.

## Reaction ODE solvers (`ode_method`)

### `'scipy'` (default)

Vectorizes all $N$ spatial nodes (or `Batch` cells) into one point-major state vector of length $N \cdot S$ and calls `scipy.integrate.solve_ivp` with the selected `scipy_method` (`'LSODA'`, `'BDF'`, `'Radau'`, `'RK45'`, `'RK23'`, `'DOP853'`). Because pointwise reactions couple only species at the same node, `'LSODA'` uses a banded Jacobian of bandwidth $S - 1$ and `'BDF'`/`'Radau'` use an explicit block-diagonal sparsity pattern.

### `'scipy_sequential'`

Runs `scipy.integrate.ode` (`'LSODA'` only) independently at each node. Useful for legacy comparisons when per-node adaptive step control is required without ROS3.

### `'batched_stiff'` (ROS3 with analytical Jacobian)

Compiles rate and `dcdt` expressions into an intermediate representation and computes the exact symbolic analytical Jacobian $\partial \mathbf{f} / \partial \mathbf{C}$ (and, when `ph_coupling='implicit'`, applies the implicit function theorem through the charge-balance root $\mathrm{d}(\text{pH})/\mathrm{d}\mathbf{C}$).

Each node integrates independently with an adaptive 3rd-order Rosenbrock method (ROS3) controlled by the scaled error norm:

$$e_s = \frac{|\hat{y}_s - y_s|}{\text{atol}_s + \text{rtol} \cdot \max(|y_{0,s}|, |y_{1,s}|)}, \qquad \max_s e_s \le 1$$

The estimate $\hat{y} - y$ is the sum of a linear part and of a part from the curvature of the rates. In fast nonlinear reactions the two can cancel, although the step is far off. So ROS3 also tests the curvature alone in a step that passed this test and the test for negative concentrations. With $\mathbf{k}_1$ from $(\mathbf{I} - \gamma h \mathbf{J})\,\mathbf{k}_1 = \gamma h\,\mathbf{f}(\mathbf{y}_0)$, the second stage differs from its linear prediction by

$$\mathbf{n} = h\,\mathbf{f}(\mathbf{y}_0 + \mathbf{k}_1) - \mathbf{k}_1 / \gamma$$

If $\mathbf{n}$ exceeds 1.65 tolerance units in any species, ROS3 solves $(\mathbf{I} - \gamma h \mathbf{J})\,\mathbf{d} = \mathbf{n}$ and rejects the step if

$$\max_s \frac{|d_s|}{\text{atol}_s + \text{rtol} \cdot \max(|y_{0,s}|, |y_{1,s}|)} > 3.3$$

If $\mathbf{f}$ is a linear function of the concentrations plus a constant, and $\mathbf{J}$ contains its slopes in both stages, $\mathbf{n}$ is zero up to rounding. A cut at zero breaks this: for a `'clip'` species that starts the step at zero, and for a rate that `non_negative_rates` cuts, $\mathbf{J}$ contains a slope of zero. So the test can also reject a step of a linear model. For smooth rates without such a cut, $\mathbf{n}$ falls with $h^3$ when $h$ becomes small. The test needs no additional evaluation of the rates. It sees only what the first two stages meet, so it does not find a rate that switches at a threshold later in the step. A cell that fails after such a rejection repeats the call without this test, unless another cell ends the call first (see `ode_max_substeps` in [species and reactions](../how-to/species-and-reactions.md)).

ROS3 evaluates its rates at the start of a step and at 0.436 of it. So neither the error estimate nor the curvature test sees a rate that ends, starts or changes later in the step. If a step has passed all other tests, ROS3 evaluates the rates at its end and compares them with the rates that it assumed there:

$$\mathbf{m} = h\,\mathbf{f}(\mathbf{y}_1) - \left(h\,\mathbf{f}(\mathbf{y}_0) + h\,\mathbf{J}_0\,(\mathbf{y}_1 - \mathbf{y}_0)\right)$$

It halves the step if, for one species, $\mathbf{m}$ is above 2 tolerance units, stays above 2 units with the mean of the slopes at both ends instead of $\mathbf{J}_0$, and still changes the concentration by more than 2 units after a solve with the slopes at the end. The rates at the end serve the next step, so the test usually costs one more evaluation per call. If the rates at the end do not agree, or if a species rests near zero, ROS3 also evaluates the rates once more together with their slopes.

A species that starts below its `atol` can grow by its own rate, or be used up although it gains, without a large error estimate. ROS3 repeats such a step with a smaller one. It does this only in nodes in which no transported species grows by more than one time constant in the step, because the reaction step does not see that transport carries a species away.

If a node has made 200 attempts after the first rejection by one of these two tests (more for an `rtol` below `1e-3`), or if it fails after one, it repeats the call without both. Then its result can be wrong as in earlier versions. This happens mostly if the solution stays on a switch, for example if oxygen is held at the threshold of its own uptake. It counts in `node_repeated`.

If a switch such as `where(O > Oc, V, 0)` uses `O` faster than it is supplied, the solution stays at `Oc`: the switch is on for a part of the time. Each step sees only one side, so a node passes the threshold again and again, and its call often fails. ROS3 then repeats the call for this node with **mixed rates**: $s$ times the rates above the threshold plus $1 - s$ times the rates below it, with the share $s$ that keeps the solution at the threshold. It does this only if the first pass over the call has failed and has passed one threshold at least three times. So a node whose first pass succeeds keeps the result that it has without mixed rates. Each side of the mix reads all other comparisons at its own place directly beside the threshold. If another comparison has a different value there, the mix is not certain. ROS3 then leaves this pass, repeats the call without mixed rates, and comes back to them only if the run would stop otherwise. At the end of the call, such a node goes directly beside its threshold, on the side where the solution is for the shorter time. The concentrations change together, as the switched reactions change them, so the mass balances stay correct. This move can also correct a small stock by a few tolerance units, if the last step has left the node a little off its threshold. The distance that stays from the threshold is about 1e-9 tolerance units, or about 1e-14 of the largest concentration in the comparison if that is more. But it takes no concentration more than about one tolerance unit away from its value at the threshold. If no such place can be found in double precision, if the move would change a concentration by more than 1 %, or if more than one switch holds the solution, the node keeps the state of its last step.

Two execution backends share identical mathematical definitions:

- `reaction_backend='numpy'` (default): vectorized NumPy ROS3 over active nodes.
- `reaction_backend='compiled'` (`porousmedialab[fast]`): Numba-compiled ROS3 with static sparse LU factorization and automatic dense partial-pivoting fallback if a check of a sparse stage solve fails, optionally parallelized across nodes via `reaction_threads > 1`.

In operator-split mode, unsupported expressions or non-finite Jacobians emit `ReactionFallbackWarning` (or `ReactionBackendWarning` on backend bypass) and fall back to the configured `scipy_method`. If several nodes of a call fail, the first failure decides how the call ends. So the error of another node, for example `attempt_limit`, can end the call before this fallback. The repeat of a node after a large curvature can change which node fails first. After `attempt_limit`, a larger `ode_max_substeps` can help.

Adaptive reaction solvers [warn about run-out](../how-to/checks-and-mass-balance.md#species-that-run-out-inside-a-step) if one reaction call takes a `'clip'` species more than 30 node tolerances below zero.

### `'rk4'` and `'butcher5'`

Fixed-step explicit 4th-order Runge-Kutta and 5th-order Butcher integrators evaluated with `numexpr`. Accuracy and stability depend directly on `dt`; `rtol`, `atol`, and `scipy_method` are ignored. Use these solvers only for models in which no species runs out; on the first reaction step in which the reactions take a `'clip'` species below zero by more than its tolerance (counting only the further fall if transport left it negative), the solver emits `ReactionStepWarning` once per model. Otherwise use `'batched_stiff'`.

## Monolithic coupled solver (`coupling='monolithic'`)

Integrates the coupled spatial-chemical system over each outer `step(dt)` with an adaptive 3rd-order L-stable Rodas3 method:

- The coupled Jacobian has block-tridiagonal structure (tridiagonal spatial transport blocks coupled to dense node-local chemical + implicit-pH blocks).
- When `Reservoir` top boundaries are attached, the lumped node-0/reservoir capacity $H + m_0$ and bioirrigation rows form a bordered sparse-C linear system solved via a structured Schur complement.
- Both NumPy (LAPACK banded) and compiled Numba (`reaction_backend='compiled'`) engines are available with zero warm recompilations across forcing updates.
- Unlike operator-split `'batched_stiff'`, monolithic mode never falls back to another solver; step failures raise `MonolithicSolverError` and roll back to the pre-step state. In a model with reacting `'clip'` or `'raise'` species or with clamped rates that the solver checks, the solver first repeats a failed column step with fewer or without checks. The first repeat that succeeds gives a `RuntimeWarning` ([details](../how-to/checks-and-mass-balance.md)).

The solver counts successive side changes of a watched rate threshold while its distance is smaller than one tolerance unit, using the threshold gradient and the tolerances of the running solve. A tenth counted change starts the outer step over at smaller tolerances, with up to four levels and the user's original positivity check on the result. If no level succeeds, the solver runs at the original tolerances and warns if that solve returns a result.

## Acid-base equilibrium solver

Charge balance is monotonic in $\text{pH}$. PorousMediaLab brackets the root automatically and solves for $[\text{H}^+]$ to machine precision, reusing the exact analytical derivative of the charge-balance equation both for Newton polishing and for implicit pH Jacobian coupling.

## Richards nonlinear solver

`RichardsModel.solve()` solves the backward-Euler mixed-form tridiagonal nonlinear system at each substep using damped Newton iteration (`scipy.linalg.solve_banded`) with backtracking line search and adaptive substep control driven by Newton iteration count and a water-content local truncation error estimate.
