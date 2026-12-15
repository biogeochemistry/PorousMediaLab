# Spatial and Temporal Discretization

## Vertex-centred finite-volume grid

`Column` discretizes $[0, L]$ at $N$ node depths $0 = x_0 < x_1 < \dots < x_{N-1} = L$ (uniform spacing $\Delta x$ or explicit `Column.from_grid(x, ...)` nodes). Each node $i$ owns a trapezoid control volume $V_i$:

$$V_0 = \frac{x_1 - x_0}{2}, \qquad V_i = \frac{x_{i+1} - x_{i-1}}{2}\;\;(0 < i < N - 1), \qquad V_{N-1} = \frac{x_{N-1} - x_{N-2}}{2}$$

Total areal inventory of species $k$ is the discrete integral:

$$I_k = \sum_{i=0}^{N-1} V_i \kappa_{k,i} C_{k,i}$$

### Interface diffusivity and advection

At each interior face $i + \tfrac{1}{2}$ between nodes $i$ and $i + 1$ separated by $\Delta x_{i+1/2} = x_{i+1} - x_i$:

- **Diffusive conductance** uses the harmonic mean of neighbouring $\kappa D$ products so a single conservative diffusive flux crosses sharp jumps in porosity or diffusivity:

  $$(\kappa D)_{i+1/2} = \frac{2 (\kappa D)_i (\kappa D)_{i+1}}{(\kappa D)_i + (\kappa D)_{i+1}}$$

- **Advection schemes (`advection`):**
  - `'central'`: linear interpolation across the face; second-order accurate on smooth uniform grids, can oscillate when directional face Péclet number $\text{Pe}_{i+1/2} = |w|\Delta x_{i+1/2}/D_{i+1/2} > 2$.
  - `'upwind'`: first-order donor-node advection on every face; non-oscillatory with added numerical diffusion $\frac{1}{2}|w|\Delta x$.
  - `'auto'`: upwinds faces where either the directional face Péclet number or an applicable boundary Péclet number exceeds `2`, and uses centered advection on remaining faces.

## Implicit $\theta$-method transport

Operator-split transport advances over step $\Delta t$ using implicit weight $\theta_t \in [0.5, 1.0]$ (`time_weight`):

$$(\mathbf{M} + \theta_t \Delta t\,\mathbf{A}) \mathbf{C}^{n+1} = (\mathbf{M} - (1 - \theta_t) \Delta t\,\mathbf{A}) \mathbf{C}^n + \Delta t\,\mathbf{b}^{n+\theta_t}$$

- $\theta_t = 0.5$: Crank-Nicolson, second-order in time for smooth transport; unconditionally stable for pure diffusion, non-negative when effective Fourier number $D \Delta t / \Delta x^2 \le 1$.
- $\theta_t = 1.0$: Backward Euler, first-order in time; unconditionally non-negative with `'upwind'` or `'auto'` advection, non-negative nonlocal exchange, and Danckwerts (`TotalFlux`) inlets; every `'flux'` side must be an outflow, stagnant, or an inlet with `2*abs(w)*dt/dx < 1` (use `'danckwerts'` at inlets).

The tridiagonal left-hand matrix is LU-factorized once via `scipy.sparse.linalg.splu` and cached across steps whenever `dt`, `D`, `w`, $\kappa$, and boundary kinds remain unchanged.

## Operator splitting (`Lie` vs. `Strang`)

In `coupling='operator_split'`:

- **Lie splitting (`splitting='lie'`, default):** Transport ($\Delta t$) $\to$ Equilibrium $\to$ Reaction ($\Delta t$) $\to$ Equilibrium. First-order in splitting error.
- **Strang splitting (`splitting='strang'`):** Half reaction ($\Delta t / 2$) $\to$ Equilibrium $\to$ Transport ($\Delta t$) $\to$ Equilibrium $\to$ Half reaction ($\Delta t / 2$) $\to$ Equilibrium. Second-order in time when paired with Crank-Nicolson transport and smooth kinetics without equilibrium splits.

## Monolithic coupled discretization (`coupling='monolithic'`)

Under `coupling='monolithic'`, the spatial transport operator, nonlocal exchange, kinetic reactions, implicit acid-base equilibrium, and any `Reservoir` boundary balance are assembled into a single coupled DAE/ODE system over all nodes and species and integrated simultaneously with an adaptive 3rd-order L-stable Rodas3 method. Because transport and reaction are never split, `splitting` and `time_weight` are unused.

## Mixed-form Richards discretization

`RichardsModel` uses a cell-centred finite-volume grid with upward elevation $z$, arithmetic-mean face conductivities, and backward Euler time stepping on total storage $S(\psi)$:

$$\Delta z_i \left(S_i^{n+1} - S_i^n\right) = \Delta t \left(q_i^{n+1} - q_{i+1}^{n+1}\right)$$

Because the residual is written directly in terms of storage differences rather than $C(\psi)\,\partial \psi/\partial t$, global water conservation holds to nonlinear Newton tolerance regardless of step size or soil nonlinearity.
