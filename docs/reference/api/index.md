# API Reference

Public classes, functions, exceptions, and submodules of PorousMediaLab.

## Core models and grids

```{eval-rst}
.. currentmodule:: porousmedialab

.. autosummary::
   :toctree: generated

   Batch
   Column
   stretched_grid
```

## Boundary conditions

```{eval-rst}
.. currentmodule:: porousmedialab

.. autosummary::
   :toctree: generated

   Fixed
   Flux
   TotalFlux
   NoFlux
   Reservoir
```

## Streaming, reactions, and diagnostics

```{eval-rst}
.. currentmodule:: porousmedialab

.. autosummary::
   :toctree: generated

   Recorder
   StepReport
   StepState
   ReactionTable
   MassBalance
   NumericalCheck
   MonolithicSolverStats
```

### Repeated solves

| Statistics field | Meaning |
| --- | --- |
| `MonolithicSolverStats.failed_solves` | Number of failed solves before the solve whose result was kept. A positive count means the step was solved again with fewer checks. |
| `MonolithicSolverStats.failed_attempts` | Internal attempts spent in those failed solves. Subtract this from `attempts` for the kept solve's attempts. |
| `MonolithicSolverStats.failed_accepted_steps` | Internal steps accepted in those failed solves. Subtract this from `accepted_steps` for the kept solve's accepted steps. |
| `MonolithicSolverStats.unresolved_crossings` | Internal steps in the kept solve accepted even though a rate that switches off ran in reverse beyond tolerance. |
| `ReactionSolverStats.node_repeated` | Number of cell restarts with a check disabled in batched ROS3, including in discarded passes. A whole-call repeat adds one per cell. |

A cell can restart more than once. Both ROS3 backends count actual restarts
across all passes, so the count can be positive even when SciPy delivers
the kept result.
For example, a singular Jacobian can send NumPy straight to SciPy while the
compiled backend first repeats the call without the clip floor, counting every cell.

A `StepReport` contains only the current step's counters, including all
reaction calls within that step. The model's counters accumulate across
successful streaming steps, reset with `reset()`, and are carried by
`get_state()` and `set_state()`. An exception during `step()` rolls back
that step and its counters. Checkpoints from before these fields were added
read zero for the new counters.

## Calibration

```{eval-rst}
.. currentmodule:: porousmedialab

.. autosummary::
   :toctree: generated

   Calibrator
   ParameterUncertainty
   ParameterSensitivity
```

## Top-level exceptions and warnings

See {doc}`../errors-and-warnings` for exact import paths including submodule-only classes.

```{eval-rst}
.. currentmodule:: porousmedialab

.. autosummary::
   :toctree: generated

   ExpressionError
   NegativeConcentrationError
   NumericalInstabilityError
   MonolithicSolverError
   CalibrationWarning
   NumericalStabilityWarning
   ReactionStepWarning
   TransportStabilityWarning
   UnusedNameWarning
```

## Public submodules

```{eval-rst}
.. autosummary::
   :toctree: generated

   plot
   export
   richardsmodel
   vg
   kinetics
   units
   metrics
   reaction_backend
   saver
   analytical_solutions
```
