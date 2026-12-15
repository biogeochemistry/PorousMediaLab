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
