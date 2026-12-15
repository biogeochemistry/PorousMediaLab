"""Public PorousMediaLab API."""
from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version('porousmedialab')
except _PackageNotFoundError:
    # Keep the source-tree fallback in sync with pyproject.toml.
    __version__ = '4.31.0'

__all__ = ['Batch', 'CalibrationWarning', 'Calibrator', 'Column', 'ExpressionError', 'Fixed', 'Flux', 'MassBalance',
           'MonolithicSolverError', 'MonolithicSolverStats',
           'NegativeConcentrationError', 'NoFlux', 'NumericalCheck', 'NumericalInstabilityError',
           'NumericalStabilityWarning', 'ParameterSensitivity', 'ParameterUncertainty',
           'ReactionStepWarning', 'ReactionTable', 'Recorder', 'Reservoir', 'StepReport', 'StepState',
           'TotalFlux', 'TransportStabilityWarning', 'UnusedNameWarning', '__version__', 'stretched_grid']
_EXPORT_MODULES = {
    'Batch': '.batch', 'CalibrationWarning': '.calibrator',
    'Calibrator': '.calibrator', 'Column': '.column',
    'ExpressionError': '.expressions', 'Fixed': '.boundary', 'Flux': '.boundary',
    'MassBalance': '.diagnostics', 'MonolithicSolverError': '.lab', 'MonolithicSolverStats': '._monolithic',
    'NegativeConcentrationError': '.lab', 'NoFlux': '.boundary',
    'NumericalCheck': '.diagnostics', 'NumericalInstabilityError': '.lab',
    'NumericalStabilityWarning': '.desolver',
    'ParameterSensitivity': '.calibrator', 'ParameterUncertainty': '.calibrator',
    'ReactionStepWarning': '.desolver',
    'ReactionTable': '.stoichiometry', 'Recorder': '.recorder', 'Reservoir': '.boundary',
    'StepReport': '.lab', 'StepState': '.lab', 'TotalFlux': '.boundary', 'TransportStabilityWarning': '.desolver',
    'UnusedNameWarning': '.expressions', 'stretched_grid': '._column_grid',
}


def __getattr__(name):
    """Load model classes on demand so utility imports stay lightweight."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(_EXPORT_MODULES[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
