# Species and Reactions

Define `Batch` and `Column` models, register dissolved, solid, and immobile species, declare stoichiometric reactions with automatic phase conversion, and configure reaction ODE solver settings.

## Creating a Batch or Column

### Batch reactor

The `Batch` class simulates 0D closed systems with one or more independent reaction cells (`N >= 1`) and no spatial transport.

```python
from porousmedialab import Batch

batch = Batch(tend=40, dt=1, units=dict(time="d", concentration="mmol/L"))
```

**Constructor parameters (`Batch`):**

- `tend` (float): End time of simulation.
- `dt` (float): Timestep for integration, or nominal width in streaming mode.
- `ode_method` (str): Reaction solver: `'scipy'` (default), `'scipy_sequential'`, `'batched_stiff'`, `'rk4'`, or `'butcher5'`.
- `N` (int): Number of independent reaction cells (default `1`), fixed at construction.
- `tstart` (float): Start time of simulation (default `0`).
- `rtol`, `atol` (float): Relative (`1e-3`) and absolute (`1e-6`) tolerances for `'scipy'`, `'scipy_sequential'`, and `'batched_stiff'`.
- `scipy_method` (str): Integrator for `'scipy'` and the `'batched_stiff'` fallback: `'LSODA'` (default), `'BDF'`, `'Radau'`, `'RK45'`, `'RK23'`, or `'DOP853'`. `'scipy_sequential'` supports `'LSODA'` only.
- `ode_max_substeps` (int): Maximum attempts per node per solver pass, including rejected steps (default `4096`). In operator-split `batched_stiff` runs, a node can use up to 16 times this limit in one call of `step()`, or six times if no species has the policy `'clip'`. With `splitting='strang'`, which solves the reactions twice in each step, these numbers double. A reaction call that is cut at changes of `TIME` (see Model time) can use these numbers for each piece between two cuts. A node that fails can repeat the call. If it has passed the threshold of a switch several times, it first repeats the call with the mixed rates of both sides (see [solvers](../science/solvers.md)). Then it gives up one of these in each repeat: the test at the end of a step, the retries for a large curvature (see [solvers](../science/solvers.md) for both), and the retries for lost supply. Then it can repeat the call without the `'clip'` floor. This pass starts with all three again, so three more repeats can follow. The last repeat uses the mixed rates again. If a node still fails, and the floor refused a step in any node, all nodes repeat the call without the floor, with up to six passes. `reaction_solver_stats.max_node_attempts` can reach ten times the limit, because it does not add the attempts before the repeat for all nodes. After a repeat of the whole call, the work statistics count only the replacement pass. The `node_repeated` counter records all ROS3 cell restarts, including in discarded passes, and a whole-call repeat adds one per cell. It can be positive even when SciPy delivers the kept result. If several nodes of a call fail, the first failure decides how the call ends. So a call can stop at this limit in one node although a singular Jacobian in another node would have led to the SciPy fallback. In this case, a larger limit can help.
- `non_negative_rates` (bool): `True` (default) clamps negative reaction rates to zero; `False` preserves both signs for reversible kinetics.
- `negative_policy` (str): `'clip'` (default), `'raise'`, or `'allow'`. See {doc}`checks-and-mass-balance`.
- `negative_tol` (float or None): Absolute negative threshold in concentration units. `None` uses solver tolerances and species scale.
- `streaming` (bool): Keep a two-slot rolling window for caller-controlled `step(dt)` calls (default `False`).
- `reaction_backend` (str): `'numpy'` (default) or `'compiled'` for `'batched_stiff'`.
- `reaction_threads` (int): Compiled reaction workers (default `1`).
- `units` (mapping or None): Declared `time` and `concentration` units. A `length` key raises `ValueError`.
- `ph_coupling` (str): `'operator_split'` (default) or `'implicit'` charge balance inside `'batched_stiff'`.

#### Many independent cells with `Batch(N=...)`

```python
batch = Batch(1.0, 0.01, "batched_stiff", N=3)
batch.add_species("O2", [0.1, 0.2, 0.3])
batch.add_species("CH4", 0.001)
batch.constants["k"] = 0.5
batch.add_reaction("oxidation", "O2 + CH4 ->", "k * O2 * CH4")
batch.solve(verbose=False)
batch.plot("O2", idx=2)
```

For `N > 1`, each initial concentration is a scalar (broadcast to all cells) or a length-`N` array. Stored concentrations, fractions, and estimated rates have shape `(N, T)`. Use `'batched_stiff'` or `'scipy_sequential'` when independent per-cell adaptive step control matters.

### 1D column

```python
from porousmedialab import Column, Fixed, TotalFlux

column = Column(length=25, dx=0.2, tend=1, dt=0.001, w=0.2, porosity=0.9)
```

**Constructor parameters (`Column` and `Column.from_grid`):**

In addition to all `Batch` solver, tolerance, policy, streaming, backend, and `ph_coupling` options (`N` is set by the grid), `Column` accepts:

- `length`, `dx` (float): Domain length and uniform grid spacing (for `Column(...)`), or explicit node array `x` (for `Column.from_grid(x, tend, dt, **kwargs)`).
- `w` (float): Default downward advection velocity / burial rate (default `0`).
- `porosity` (float, length-`N` array, callable, or None): Pore volume fraction in `(0, 1]`. A callable `f(x)` receives a copy of the depth grid and runs once.
- `time_weight` (float): Implicit transport weight in `[0.5, 1.0]`, from Crank-Nicolson (`0.5`, default) to backward Euler (`1.0`).
- `advection` (str): `'central'` (default), `'upwind'`, or `'auto'`.
- `numexpr_threads` (int or None): Optional process-wide numexpr thread count for `'rk4'`, `'butcher5'`, and their rate reconstruction.
- `splitting` (str): `'lie'` (default) or `'strang'`. Ignored under `coupling='monolithic'`.
- `coupling` (str): `'operator_split'` (default) or `'monolithic'` coupled transport-reaction-pH integration. Requires `streaming=True` and `ode_method='batched_stiff'`.
- `max_step` (float or None): Optional maximum internal sub-step width in model time units for `coupling='monolithic'`. If a part of a rate that depends only on `TIME` bends by more than a tenth of its largest size inside a column step, the solver takes internal steps of at most a tenth of this column step. It does the same if a whole rate, or a factor that meets a species, changes by more than half of its largest size. `TIME` inside a switch, such as `where(TIME > 5, 1, 0)`, does not count for this second threshold. The solver uses the smaller of this limit and `max_step`. If the step does not finish like that, the solver starts it again without this limit. If that succeeds, it warns once per model. For a pulse shorter than a third of the column step, set `max_step` to at most a third of its length.
- `units` (mapping or None): Declared `length`, `time`, and `concentration` units.

## Adding species

### Batch species

```python
batch.add_species(name="O2", init_conc=0.2, atol=1e-9, negative_policy="raise")
```

- `name` (str): Species identifier (`'TIME'` is reserved by the solver).
- `init_conc` (float or array): Scalar or length-`N` array.
- `negative_policy` (str or None): Overrides model policy (`'clip'`, `'raise'`, or `'allow'`).
- `allow_negative` (bool or None): Legacy alias for `negative_policy='allow'`. `'Temperature'` is signed by default.
- `atol` (float or None): Per-species absolute tolerance in concentration units.

### Column species (dissolved, solid, and immobile)

```python
column.add_species("O2", D=368, init_conc=0, top=Fixed(0.231))
column.add_species("OM", D=20, init_conc=10, phase="solid", top=TotalFlux(100))
column.add_species("N2_sink", init_conc=0.0, mobile=False)
```

- `name` (str): Species identifier.
- `D` (float or length-`N` array): Positive effective diffusivity at the grid nodes.
- `init_conc` (float or length-`N` array): Initial concentration profile.
- `phase` (str or None): `'aqueous'` uses column porosity $\phi$ (default when `theta` is omitted); `'solid'` uses $1 - \phi$ and requires $\phi < 1$ everywhere.
- `theta` (float or length-`N` array): Explicit volume fraction. Supply `theta` when the column has no `porosity` or when a species uses its own carrier.
- `density` (float, length-`N` array, or None): Solid density (mass per solid volume). Requires `phase='solid'`; capacity becomes $\kappa = \theta \rho$.
- `top`, `bottom`: Boundary objects (`Fixed`, `Flux`, `TotalFlux`, `NoFlux`, or `Reservoir` at top under monolithic coupling). Omitted sides default to `NoFlux()`.
- `w`, `time_weight`, `advection`: Optional per-species transport overrides.
- `mobile` (bool or None): Set `False` for immobile species and omit `D`, `w`, and boundaries. `int_transport` is the legacy alias.
- `negative_policy`, `allow_negative`, `atol`: Same semantics as `Batch`.

If you supply both `theta` and `phase` on a column with porosity, `theta` must match the phase fraction at every node. Species of the same declared phase must share identical `theta` arrays.

#### Legacy positional form

A non-string first positional argument selects the legacy signature:

```python
column.add_species(0.9, "O2", 368, 0, 0.231, "dirichlet", 0, "flux")
```

Mixing `bc_*` keyword fields with boundary objects (`Fixed`, `Flux`, `TotalFlux`, `NoFlux`, `Reservoir`) raises `ValueError`.

## Declaring reactions with `add_reaction`

Use `add_reaction(name, equation, rate, per=...)` to derive per-species derivatives directly from stoichiometry and apply automatic cross-phase scaling:

```python
from porousmedialab import Column, TotalFlux

column = Column(length=1, dx=0.1, tend=0.1, dt=0.01,
                porosity=lambda x: 0.7 + 0.2 * (1 - x))
column.add_species("A", D=0.1, init_conc=1, top=TotalFlux(0), bottom=TotalFlux(0))
column.add_species("S", init_conc=0.1, mobile=False, phase="solid", density=2.65)

column.add_reaction("precipitation", "A -> S", "0.5 * A", per="aqueous")
column.add_reaction("dissolution", "S -> A", "0.2 * S", per="S")
print(column.reaction_table())
column.solve(verbose=False)
total_inventory = column.inventory("A") + column.inventory("S")
```

Register species and constants before calling `add_reaction`. Equation rules:

- Separate terms with `+` and sides with `->`. Either side may be empty for a source or sink.
- Separate stoichiometric coefficients from species names with a space. Coefficients can be numbers, fractions (`1/4`), or parenthesized expressions of model constants (`(yield_A) A -> S`).
- A mapping such as `{"A": -2, "S": 1}` is equivalent to `"2 A -> S"`.
- In a `Batch`, `per` must be `None` (one volume basis per cell).

| `per` | Rate carrier basis |
| --- | --- |
| `None` (default) | Common capacity of all participating species; raises if capacities differ. |
| `'aqueous'` or `'solid'` | Pore-water or solid volume fraction. At least one species must declare that phase. |
| A species name | That species' carrier capacity (including solid mass if `density` is set). |

Phase names take precedence over species names. Call `model.reaction_table()` to inspect equations, rates, carriers, and stoichiometry before phase conversion, and `model.effective_dcdt()` to inspect the final derivative expressions used by the solver.

### Monod and inhibition helpers

Build readable rate expressions with `porousmedialab.kinetics`:

```python
from porousmedialab.kinetics import inhibition, monod

rate = "k * OM * " + monod("NO3", "Km_NO3") + " * " + inhibition("O2", "Km_O2")
```

### Manual rates and `add_rate`

You can combine `add_reaction` with manual `add_rate(name, expression, per=...)` and `dcdt[species]` entries:

- `column.add_rate(name, expression, per='aqueous')` registers a rate on a declared carrier basis and converts it automatically whenever it appears linearly in `dcdt`.
- Plain `model.rates[name] = expression` or `add_rate(..., per=None)` stores an unscaled rate.
- With `F = theta_solid / theta_aqueous`, a pore-water rate written into a solid target scales as `R / F`, a solid rate into a pore-water target scales as `R * F`, and any other differing pair scales as `R * (kappa_rate / kappa_target)`.
- Converted rates may appear in sums, unary signs, products with non-converted coefficients, or division numerators. Nonlinear uses (`R**2`, `1/R`, `exp(R)`) raise an error when conversion is needed.

Whole numbers in rates: a power of two whole numbers, for example `10 ** -pKa` with `pKa = 7`, is computed with floats, so whole numbers above `2**53` are rounded in it. If such a power is used, directly or through a function or rate, in an expression with other elements than arithmetic, comparisons of values (such as `<` or `==`) and simple functions such as `where` or `exp`, all powers of the model stay whole numbers. Such elements are for example an index, a list, `is`, `np.take`, `np.interp`, a method of an array, or a call through a name from `functions`, such as `clip` with `functions['clip'] = 'np.minimum'`. The same holds for a power directly below `&`, `|`, `^`, `~`, `<<` or `>>`, but not for a comparison of powers there, as in `(10 ** E > 0.5) & (X > 1)`. A function or rate that holds only the result of a comparison, such as `10 ** E > 0.5`, does not count as a power in the expressions that read it. A negative exponent can then stop the run, or give 0 with `'rk4'` and `'butcher5'`: write `10.0 ** E` in such a model. Whole-number arrays in `constants` are computed with 64 bits.

## Constants and updating constants between steps

Store scalar or length-`N` array parameters in `model.constants`:

```python
batch.constants["k1"] = 0.1
batch.constants["Km"] = 0.001
```

Use `set_constants()` to update existing constants between steps without rebuilding the solver:

```python
def run_with_forcing(Nz, tend, dt, Tz, day_frac):
    wc = Batch(tend, dt, "batched_stiff", N=Nz)
    wc.add_species("DOC", 1.0)
    wc.constants.update(T=20.0, DayFrac=1.0, k=0.1)
    wc.rates["decay"] = "k * 1.07**(T - 20) * DayFrac * DOC"
    wc.dcdt["DOC"] = "-decay"
    wc.reset()
    for i in range(1, wc.time.size):
        wc.set_constants(T=Tz[:, i - 1], DayFrac=day_frac[i - 1])
        wc.integrate_one_timestep(i)
    return wc
```

`set_constants()` also accepts acid-base updates (`pKa=...`, `pKw=...`, `conc_to_molar=...`) and validates the full update before mutating state. After updating constants mid-run, `reconstruct_rates()` warns that it evaluates stored concentrations using the current constants.

## Rate expressions and `TIME`

Portable operators and functions supported across all five reaction solvers:

- **Operators:** `+`, `-`, `*`, `/`, `**`
- **Functions:** `exp`, `log`, `log10`, `sqrt`, `sin`, `cos`, `tan`, `abs`, `where`
- **Branches of `where()`:** Both branches are evaluated in all cells, and only the selected value counts. `where(Om > 1, k * (Om - 1)**1.5, 0)` is therefore valid for `Om` below 1. If an invalid operation such as `sqrt(-1)` makes the selected value or the condition `NaN`, the adaptive solvers stop, while `'rk4'` and `'butcher5'` can continue. Two cases still stop `'scipy'`, `'scipy_sequential'` and the SciPy fallback of `'batched_stiff'` in a branch that is not selected: a Python error from constants alone, as in `k / (K - K)`, and a `NaN` condition in an operation that needs all of its values, such as `if`, `and`, `or`, `not`, a chained comparison, `np.clip()`, `.sum()` or the `where=` option of a NumPy function. Use `where()` with `&`, `|` and `~` instead. These solvers look for a `NaN` condition only after an invalid operation. A `NaN` that you set as a constant is not such an operation, so a condition with it can pass without an error.
- **Model time:** Use `TIME` in `functions`, `rates`, and `dcdt`. The solver starts `TIME` at `tstart` and advances it with `d(TIME)/dt = 1`. It excludes `TIME` from transport, `state`, `mass_balance()`, and exports. `reconstruct_rates()` reads `TIME` at the saved times.
  - With operator splitting, the solvers `'scipy'`, `'scipy_sequential'` and `'batched_stiff'` look for changes in ordered comparisons (`<`, `<=`, `>`, `>=`) of `TIME` and constants. `'batched_stiff'` also looks for the bends of `abs()` of such expressions. For example, `where((TIME > 2.1) & (TIME < 2.2), q, 0)` adds two cuts when both times fall in a reaction call. Constants can have a different value at each node. A Strang step has two reaction calls. A call that stops after a cut runs again as one call. In a call with a cut, these solvers take internal steps of at most `dt`/16, and `'batched_stiff'` takes at least four steps between two cuts. The SciPy solvers also use 0.3 times `rtol` and `atol` (0.03 times with `scipy_method='BDF'`). This does not reduce `rtol` below `1e-12`, and a smaller `rtol` that you set stays. Their repeat with BDF keeps its own tolerances. A call shorter than 262,144 times the last digit of `TIME` has no cuts: at a `TIME` of `1.7e9` this is about `0.06`.
  - A smooth pulse, a rate that swings several times inside a step or a pulse, a switch driven by a clock species, or a switch on a concentration still needs a step short enough for the solver to see it. Sampling can miss frequent or very short changes in a nonlinear comparison, even with 65,537 sample points. `'rk4'` and `'butcher5'` do not look for changes of `TIME`. With these solvers, use a `dt` that is short against each pulse, or use one of the other solvers for models with short pulses. Reduce `dt` when a pulse is missed. If a concentration passes its threshold by only a few tolerance units (`atol + rtol * abs(C)`), try `rtol=1e-4` and `atol=1e-7`.
  - The coupled solver uses its own `max_step` limit.

`'scipy'`, `'scipy_sequential'`, and `'batched_stiff'` also accept `np.<function>` and legacy step-local `t` (emitting a `FutureWarning`; scheduled for removal in 5.0). `'rk4'` and `'butcher5'` accept additional numexpr functions such as `tanh`, excluding array reductions (`max`, `min`, `sum`, `prod`). Use `where(a > b, a, b)` for elementwise maximum. Invalid names raise `ExpressionError` before the run, and unused rates or constants trigger `UnusedNameWarning`.

## Solver tolerances, reversible rates, and `batched_stiff`

- **Trace species:** The default `atol=1e-6` can be too coarse for trace species. Lower `atol` on the model or pass `add_species(..., atol=...)` per species (never recompiles Numba kernels). When a species has explicit `atol`, effective `negative_policy='raise'`, and positive `negative_tol`, `atol <= negative_tol` is required.
- **Reversible kinetics:** Set `non_negative_rates=False` to keep signed rates such as `k * (Omega - 1)`. Multiply dissolution branches by a smooth factor such as `M` or `M / (M + eps)` so dissolution vanishes as the solid phase `M` approaches zero. To clamp a single rate while others stay signed, write `where(x > 0, x, 0)`.
- **Rates that switch on or off (`batched_stiff`):** ROS3 retries a step with a smaller step size when a clamped rate switches off and the predicted reverse transfer exceeds the solver tolerance. If another clamped rate takes over, ROS3 checks the net effect before deciding whether to retry. ROS3 also retries a step if a clamped rate is off at its start and on at the trial end, and all of this holds: the argument of the clamp in the second stage is at most a tenth of its value at the trial end, the estimated missed transfer exceeds the tolerance of at least one affected species, and the argument at the trial end exceeds twice the tolerance that its inputs pass on to it. The next attempt aims at the start of the rate and is 0.2 to 0.85 times as long. `reaction_solver_stats.node_crossing_unresolved` counts steps accepted although a check failed: after 24 retries for rates that stop, after 24 for rates that start, after 24 for lost supply (see "Supply above a saturated uptake" below), after 24 for the test at the end of a step and 24 for growth from below `atol` (see [solvers](../science/solvers.md)), after half of the attempts (`ode_max_substeps`) for products, or if a smaller step could not advance time. If this counter is positive, use a smaller `dt`. For lost supply, first try the `atol` given there. The check of clamped rates covers the automatic clamp of `non_negative_rates=True` in operator-split runs. Write `k * (Ca - K)` to use it. The check also covers hand-written clamps in the form `k * M * where(Ca > K, Ca - K, 0)`, where `K` is a constant. With `non_negative_rates=True`, they are not checked if the solver cannot tell from the formulas that every rate used in `dcdt` is nonnegative, for example because of a rate such as `k * (Ca - K)`, `k * (1 - O2 / (Km + O2))` or `where(Ca >= K, Ca - K, 0)`. If the model has neither an automatic clamp that can close nor a clamp in this form, ROS3 also recognizes other spellings: scaled threshold differences such as `where(Ca > K, Ca / K - 1, 0)`, minus signs inside `where()`, and powers from 1 to below 2. The check can miss conditions with `&` or `|`, jumps, values that are nonzero at the threshold, powers below 1 or at least 2, predicates multiplied by a rate such as `(Ca > K) * (Ca - K)`, factors of unknown sign such as `1 - phi` inside `where()`, and other functions that are 0 at the threshold, such as `1 - K / Ca` or `log(Ca / K)`. In a product of two clamps, or when one clamp is inside another, it can miss one of them, or both if one has a named exponent. For these models, and when a named factor or divisor is negative, compare with `rtol=1e-5` and `atol=1e-8`. In 291 random one-cell models with a clamp that was not covered, 9 were wrong by more than 5 tolerance units, 2 with steps of `dt / 10`, and none with these tolerances. This includes powers of 2 or more: of 300 random one-cell models each, 9 with power 2 and 4 with power 3 were wrong by more than 5 tolerance units, and none with these smaller tolerances. You can also set `non_negative_rates=False`. This removes the automatic clamp from every rate, so write each rate that must not become negative with its own clamp, such as `where(Ca > K, Ca - K, 0)`. A very stiff model with hand-written clamps can need more attempts than before version 4.35.1; if a run stops at the attempt limit, raise `ode_max_substeps`. A rate that switches on and off again inside one step can still be missed. A smaller `dt` helps. If the argument of the clamp contains a product such as `Fe * S`, or a species multiplies a hand-written clamp as `M` does above, and the second stage falls below the threshold, ROS3 takes the step again as two halves and retries with a smaller step if the two ends differ by more than the tolerance. A species that follows only one of two opposite rates, such as precipitation and dissolution, can still be wrong without a warning. Lower `rtol` and `atol` together to check this.
- **Solutions that stay on a switch (`batched_stiff`, operator split):** If a rate such as `V * where(O > Oc, 1, 0)` uses `O` faster than it is supplied, `O` stays at `Oc`, and the rate has no single value there. The solver first tries the call as for any other rate. If this fails, it mixes the rates of both sides, so that `O` stays at `Oc` and the uptake is equal to the supply (see [solvers](../science/solvers.md)). You do not need to replace the switch by a ramp. The result can still be wrong without a message in rare cases: in a test with 660 random models (chains of reactions, columns and networks), two were wrong by more than five tolerance units. It can also be wrong if a reaction changes two species, and the one at its threshold has a concentration of more than about 1e14 tolerance units of the other one. Then rounding decides on which side of the threshold the node is. In tests with such models, the largest error without a message was 67 tolerance units. It can be much larger if the small species has a threshold of its own close to its concentration. The tolerances decide how exactly the solver knows the time at which a threshold is passed. Compare with `rtol=1e-5` and `atol=1e-8` if another rate depends on a threshold that is only a few tolerance units away from the solution.
- **Rates that switch off (`coupling='monolithic'`):** The monolithic solver makes a similar check at every node, for each clamp whose argument depends on a species and whose rate changes one. It decides first with the automatic clamps that can close, or, if there are none, with hand-written clamps such as `where(Ca > K, Ca - K, 0)`. If the wider recognition changes this list, it decides a second time with the wider list and uses the smaller of the two step sizes. If the predicted reverse transfer exceeds one tolerance unit of a species, which is `atol + rtol * c` with the larger absolute value `c` of its concentration at the two ends of the step, the solver repeats the internal step for all nodes. The new step aims at the first predicted zero of a rate that contributes at least `1/n` of a unit, if `n` rates stop in the node. It is at least 0.0001 and at most 0.98 times as long. If rates stop in one node after another, as at a moving front, this needs many more attempts: 83 instead of 8 for 41 nodes at the default tolerances. If another clamped rate starts in the same node inside the step, a decision allows the step as long as it predicts that the net change of each species is wrong by at most two tolerance units. This also holds for a rate that is not opposed to the one that stops. The net change can be accurate even if the `rate_amounts` of the two rates are wrong, also in sign. If the solver accepts a step after 24 retries in a row, it issues one `RuntimeWarning` per model. If a column step fails with these checks, the last solve runs without them, also with a warning (see [checks and mass balance](checks-and-mass-balance.md)). Set a smaller `max_step` or `dt` in that case. It does not check rates that switch on, and it can miss a rate that stops and starts again inside one step. A smaller `max_step` helps there too. For switches without a crossing check, compare with `rtol=1e-5` and `atol=1e-8`. Of 140 random columns with clamps that the solver did not watch, 97 finished with a step of `dt`, and 16 of them were wrong by more than 5 tolerance units. With ten steps of `dt / 10`, 132 finished and 30 were wrong. With `rtol=1e-5` and `atol=1e-8`, 137 of 219 such columns finished and none was wrong by more than 5 units of the default tolerance. The other 82 stopped at the attempt limit.
- **Hand-written clamps at zero.** The comparison and the branch it guards agree when a species is used up: with `Me = 0`, `where(Me * S / Ksp > 1, k * (Me * S / Ksp - 1), 0)` is 0. This does not hold for a species with a singular position anywhere in the model, nor for a model that uses one name twice (see [checks and mass balance](checks-and-mass-balance.md)). A `'clip'` species then reads at least `1e-16` in both places, so with `S / Ksp` above 1e16 the rate continues without the metal. A `'raise'` species with a singular position reads `max(c, 1e-16)` in the comparison and `max(c, 0)` in the branch. Write `Ksp` as a constant: `where(Me * S > 1e-20, ...)` takes the number for a guard, so `Me` keeps `1e-16` and the rate continues without the metal. An on/off test such as `where(C > 0, k, 0)` stays on at zero, so its sink keeps consuming an absent species. Let the sink vanish with its reactant instead, for example `k * C / (Km + C)`.
- **Hand-written clamps at a threshold (`batched_stiff`).** Write `k * where(Ca > K, Ca - K, 0)`, which is off at its threshold. `where(Ca >= K, Ca - K, 0)` and `where(Ca < K, 0, Ca - K)` are on there. If a step starts exactly at `K` and the other reactions lower `Ca`, such a rate can run in reverse and take mineral that should have stayed, without a warning. This happens with `non_negative_rates=False`, and with the default `non_negative_rates=True` if the clamp stands directly in `dcdt`. The form with `>` can need more attempts. It can also miss a small transfer if `Ca` falls below `K` and returns within the same step, or if another rate starts later in the step. Compare the results with a run at a smaller `dt`. Keep the difference inside `where()`: with `non_negative_rates=False`, or directly in `dcdt`, no check covers `k * (Ca > K) * (Ca - K)`. The value must be 0 at the threshold of the comparison: the solver recognizes `where(Ca * CO3 > K, Ca * CO3 / K - 1, 0)`, but not `where(Ca > K, Ca / K2 - 1, 0)` or `where(Ca > 0.4, Ca / 0.3 - 1, 0)`. With `coupling='monolithic'`, a clamp that is on at its threshold can take up to about 2e-4 of `K` from the mineral if the run starts exactly at `K`. A clamp that is off there avoids this loss, but can need many more attempts if a supply raises `Ca` from `K`.
- **Clamped rates with negative constants.** A rate such as `k * (1 - Om) * A` with a constant `Om` above 1 stays 0. With `'raise'`, keep divisors positive: if a sum such as `m + (1 - Om) * B` is negative and divides the rate, `batched_stiff` can turn a supplied `A` into product.
- **Reversible rates that start from zero.** With `non_negative_rates=False`, write `kf * A - kf / Keq * B` instead of `kf * A * (1 - B / (Keq * A))`. The second form divides by `A`, and for a `'raise'` species it stays 0 at `A = 0`.
- **Species that run out (`batched_stiff`):** Make each sink vanish with its reactant, for example `k * A / (Km + A)`. A sink such as `R = k` keeps consuming an absent species. Starting with an absent reactant at `k = 1` and `dt = 0.1` took 24 attempts with default tolerances and 40 with `rtol = 1e-6` and `atol = 1e-10`. The cost depends on the rate, step size and tolerances. Keep `atol` at or below a third of the half-saturation constant `Km` of a species that a source supplies near zero, for example `add_species('NH4', ..., atol=3e-8)` for `Km = 1e-7`. With a larger `atol`, the solver can lose the supply of a step (see the next entry) or alternate around zero until it reaches `ode_max_substeps`. Write such an uptake as `V * A / (Km + A)`. The piecewise form `where(A > Km, V, V * A / Km)` can lose the supply with a smaller `atol` too. Use `negative_policy='clip'` if the species must not be negative: with `'allow'` or `negative_tol=0`, a step can carry a species that runs out far below zero, and `'raise'` with the default `negative_tol` stops this only beyond its tolerance (see [checks and mass balance](checks-and-mass-balance.md)).
- **Supply above a saturated uptake (`batched_stiff`):** If a species starts a step near zero and its supply exceeds an uptake such as `V * A / (Km + A)` or `where(A > Km, V, V * A / Km)`, one large step can lose the part of the supply that the uptake cannot take. In operator-split runs, ROS3 checks for this if the species starts the step at or below 100 times its `atol`, and it retries the step with a smaller step size when the check finds a loss. This can need many more attempts. If a cell with such retries reaches `ode_max_substeps`, its step size underflows, or its rates or Jacobian are not finite at the start of a step, ROS3 repeats the call for this cell once without them. If the cell also had retries of the test at the end of a step or for a large curvature (see [solvers](../science/solvers.md)), ROS3 first repeats the call without those, but still with the check for lost supply. Other errors, such as `NegativeConcentrationError`, do not lead to this repeat. Steps that ROS3 accepts although the check asked for a retry count in `reaction_solver_stats.node_crossing_unresolved`. If this counter is positive or a run stops at `ode_max_substeps`, first try an `atol` of the species at or below a third of `Km`, then a smaller `dt`. This is a first setting to try, not a guarantee. In tests with a constant supply, `V * A / (Km + A)` lost no supply at any `atol` from a third to a millionth of `Km`. This check does not find every loss, but the test of the rates at the end of a step (see [solvers](../science/solvers.md)) finds most of the others. Random models with one node that were more than five tolerance units off in 4.37.3 and are now, at the default tolerances: 263 and 14 of 298 with a supply behind a switch such as `where(X > Z, 1, 0)`, 6 and 0 of 300 with a supply that rises above the uptake late in a step, 27 and 1 of 300 with a second sink that switches on within a few `atol` above zero, and 3 and 2 of 300 with two sinks below `atol` that share one supply.
- **LSODA limits:** Avoid `rtol < 100 * eps` or `atol <= 1e-155` when any component starts at zero. LSODA can fail or stall next to a species that is used up. `'scipy'` and `'scipy_sequential'` then solve this reaction step again with BDF and `rtol` of at most `1e-6`. `'scipy'` limits LSODA to 50,000 evaluations in each tenth of a step. If BDF fails too, `'scipy'` tries LSODA once more with 50,000 evaluations in each 1 % of the step. If the step still fails, use a smaller `dt`, a tighter `rtol` or `'batched_stiff'`.
