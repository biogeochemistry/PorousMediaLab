# Errors and Warnings

Complete catalog of PorousMediaLab exceptions and warnings with their exact import paths. Classes not re-exported from the top-level `porousmedialab` package list their defining submodule explicitly.

## Exceptions

| Exception | Base class | Exact import path | When raised |
| --- | --- | --- | --- |
| `ExpressionError` | `ValueError` | `from porousmedialab import ExpressionError` | Invalid syntax, unsupported function, or unknown symbol in `rates`, `dcdt`, or `functions`. |
| `NegativeConcentrationError` | `ValueError` | `from porousmedialab import NegativeConcentrationError` | Concentration falls below negative tolerance under `negative_policy='raise'`. Reports species, node/depth, stage, step, time, tolerance, and violation count. |
| `NumericalInstabilityError` | `RuntimeError` | `from porousmedialab import NumericalInstabilityError` | Non-finite floating-point value (`NaN`/`Inf`) encountered during transport or reaction integration. If an invalid operation makes a reaction rate in use `NaN` with a SciPy solver, the message usually names the species and the cell, or says that a condition is `NaN`. With `ph_coupling='implicit'`, the SciPy fallback of `batched_stiff` raises `ODESolverError` with the cell only. |
| `MonolithicSolverError` | `NumericalInstabilityError` | `from porousmedialab import MonolithicSolverError` | Step failure in `coupling='monolithic'` (`attempt_limit`, `underflow`, `nonfinite`, `singular`, or `ph_root`). Always rolls back to the pre-step state. |
| `RichardsConvergenceError` | `RuntimeError` | `from porousmedialab.richardsmodel import RichardsConvergenceError` | `RichardsModel.solve()` exhausts `dt_min` or `max_steps` on a difficult retention curve or boundary transient. |
| `ODESolverError` | `RuntimeError` | `from porousmedialab.desolver import ODESolverError` | Underlying SciPy ODE solver (`solve_ivp` or `scipy.integrate.ode`) fails to converge across a reaction step. |
| `InvalidBoundaryConditionError` | `ValueError` | `from porousmedialab.desolver import InvalidBoundaryConditionError` | Invalid boundary condition type string or malformed boundary specification. |
| `EquationError` | `ValueError` | `from porousmedialab.stoichiometry import EquationError` | Malformed chemical equation or invalid stoichiometric expression passed to `add_reaction()`. |

## Warnings

| Warning | Base class | Exact import path | Meaning |
| --- | --- | --- | --- |
| `NumericalStabilityWarning` | `UserWarning` | `from porousmedialab import NumericalStabilityWarning` | Base class for numerical stability warnings. |
| `TransportStabilityWarning` | `NumericalStabilityWarning` | `from porousmedialab import TransportStabilityWarning` | Loss of implicit transport positivity, anti-diffusive central boundary rows ($\text{Pe} > 2$), or explicit nonlocal exchange weight exceeding the sign-preservation bound. |
| `ReactionStepWarning` | `NumericalStabilityWarning` | `from porousmedialab import ReactionStepWarning` | Explicit reaction solver (`rk4` / `butcher5`) step size exceeds the local Jacobian stability estimate of the initial state. The products can still be right if the fast rate belongs to a `'clip'` species that runs out. |
| `RuntimeWarning` | `Warning` | built-in | In a step in which a `'clip'` species runs out, `batched_stiff`, `rk4` or `butcher5` had to keep a result in which clipping can create mass. One per model. See [Species that run out inside a step](../how-to/checks-and-mass-balance.md#species-that-run-out-inside-a-step). |
| `UnusedNameWarning` | `UserWarning` | `from porousmedialab import UnusedNameWarning` | One or more declared `constants`, `rates`, or `functions` are never referenced by any active expression. |
| `CalibrationWarning` | `UserWarning` | `from porousmedialab import CalibrationWarning` | Bound-active parameter, unidentifiable parameter, or undefined sensitivity in `Calibrator.uncertainty()` / `Calibrator.sensitivity()`. |
| `ReactionFallbackWarning` | `UserWarning` | `from porousmedialab.desolver import ReactionFallbackWarning` | `ode_method='batched_stiff'` fell back to the configured `scipy_method` (unsupported expression, constant binding, or non-finite analytical Jacobian). |
| `ReactionBackendWarning` | `ReactionFallbackWarning` | `from porousmedialab.desolver import ReactionBackendWarning` | `reaction_backend='compiled'` was requested but could not run (for example Numba absent or unsupported topology); operator-split solver ran NumPy ROS3 instead. |

## Filtering warnings in Python

Use the exact import path when catching or filtering submodule-only warnings:

```python
import warnings
from porousmedialab.desolver import ReactionBackendWarning, ReactionFallbackWarning

with warnings.catch_warnings():
    warnings.simplefilter("error", ReactionFallbackWarning)
    model.solve(verbose=False)
```
