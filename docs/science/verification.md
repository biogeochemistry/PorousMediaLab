# Verification and Analytical Benchmarks

PorousMediaLab includes analytical benchmark solutions in `porousmedialab.analytical_solutions` and exact discrete conservation checks to verify solver accuracy and convergence.

## Analytical solutions

The `porousmedialab.analytical_solutions` module provides closed-form solutions and comparison helpers for three canonical 1D problems:

1. **Advection-dispersion (Ogata-Banks, 1961):** semi-infinite domain with constant velocity $w$, dispersion $D$, and fixed inlet concentration $C_0$:

   $$C(x, t) = \frac{C_0}{2}\left[\operatorname{erfc}\!\left(\frac{x - w t}{2\sqrt{D t}}\right) + \exp\!\left(\frac{w x}{D}\right)\operatorname{erfc}\!\left(\frac{x + w t}{2\sqrt{D t}}\right)\right]$$

2. **Pure diffusion into a semi-infinite medium:** error-function solution for $w = 0$ and fixed surface concentration $C_0$:

   $$C(x, t) = C_0 \operatorname{erfc}\!\left(\frac{x}{2\sqrt{D t}}\right)$$

3. **First-order decay with advection and dispersion:** steady-state and transient decay profiles verifying transport-reaction coupling and splitting order.

## Convergence verification practices

When building a new biogeochemical model:

1. **Pre-run diagnostics:** Call `model.check()` to verify local Péclet, Courant, Fourier, stretch-ratio, and reaction step limits.
2. **Discrete conservation:** Assert `model.mass_balance().closes(1e-10)` (or tighter) after every run. For monolithic + `Reservoir` models, also verify the combined sediment + reservoir identity documented in {doc}`conventions`.
3. **Grid refinement:** Halve `dx` (or reduce `dx_min` and `growth` in `stretched_grid`) and confirm that boundary fluxes and profile peaks converge within your scientific tolerance.
4. **Time-step and splitting convergence:** Compare `dt` and `dt / 2` (and, where steep boundary layers exist, compare `coupling='operator_split'` against `coupling='monolithic'`) to quantify operator-splitting error.
5. **Solver cross-check:** For stiff kinetics, compare `ode_method='batched_stiff'` against `ode_method='scipy'` with `scipy_method='BDF'` or `'Radau'` at tightened `rtol=1e-6, atol=1e-10`.

See {ref}`sphx_glr_gallery_verification_plot_analytical_benchmarks.py` for an executed grid and time-step convergence study.
