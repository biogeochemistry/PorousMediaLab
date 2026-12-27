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

Two execution backends share identical mathematical definitions:

- `reaction_backend='numpy'` (default): vectorized NumPy ROS3 over active nodes.
- `reaction_backend='compiled'` (`porousmedialab[fast]`): Numba-compiled ROS3 with static sparse LU factorization and automatic dense partial-pivoting fallback if any sparse check fails, optionally parallelized across nodes via `reaction_threads > 1`.

In operator-split mode, unsupported expressions or non-finite Jacobians emit `ReactionFallbackWarning` (or `ReactionBackendWarning` on backend bypass) and fall back to the configured `scipy_method`.

### `'rk4'` and `'butcher5'`

Fixed-step explicit 4th-order Runge-Kutta and 5th-order Butcher integrators evaluated with `numexpr`. Accuracy and stability depend directly on `dt`; `rtol`, `atol`, and `scipy_method` are ignored. Use these solvers only for models in which no species runs out; on the first reaction step in which the reactions take a `'clip'` species below zero by more than its tolerance (counting only the further fall if transport left it negative), the solver emits `ReactionStepWarning` once per model. Otherwise use `'batched_stiff'`.

## Monolithic coupled solver (`coupling='monolithic'`)

Integrates the coupled spatial-chemical system over each outer `step(dt)` with an adaptive 3rd-order L-stable Rodas3 method:

- The coupled Jacobian has block-tridiagonal structure (tridiagonal spatial transport blocks coupled to dense node-local chemical + implicit-pH blocks).
- When `Reservoir` top boundaries are attached, the lumped node-0/reservoir capacity $H + m_0$ and bioirrigation rows form a bordered sparse-C linear system solved via a structured Schur complement.
- Both NumPy (LAPACK banded) and compiled Numba (`reaction_backend='compiled'`) engines are available with zero warm recompilations across forcing updates.
- Unlike operator-split `'batched_stiff'`, monolithic mode never falls back to another solver; step failures raise `MonolithicSolverError` and roll back to the pre-step state. In a model with reacting `'clip'` or `'raise'` species or with clamped rates that the solver checks, the solver first repeats a failed column step with fewer or without checks. The first repeat that succeeds gives a `RuntimeWarning` ([details](../how-to/checks-and-mass-balance.md)).

## Acid-base equilibrium solver

Charge balance is monotonic in $\text{pH}$. PorousMediaLab brackets the root automatically and solves for $[\text{H}^+]$ to machine precision, reusing the exact analytical derivative of the charge-balance equation both for Newton polishing and for implicit pH Jacobian coupling.

## Richards nonlinear solver

`RichardsModel.solve()` solves the backward-Euler mixed-form tridiagonal nonlinear system at each substep using damped Newton iteration (`scipy.linalg.solve_banded`) with backtracking line search and adaptive substep control driven by Newton iteration count and a water-content local truncation error estimate.
