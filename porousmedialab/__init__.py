"""Public PorousMediaLab API.

Top-level model classes and the ``plot`` submodule load lazily via
``__getattr__`` so ``import porousmedialab`` does not import Matplotlib.
Note that ``from porousmedialab import *`` binds ``Batch``, ``Column``,
and ``plot``, which triggers the Matplotlib import.
"""
from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version('porousmedialab')
except _PackageNotFoundError:
    # Keep the source-tree fallback in sync with pyproject.toml.
    __version__ = '4.35.10'

__all__ = ['Batch', 'CalibrationWarning', 'Calibrator', 'Column', 'ExpressionError', 'Fixed', 'Flux', 'MassBalance',
           'MonolithicSolverError', 'MonolithicSolverStats',
           'NegativeConcentrationError', 'NoFlux', 'NumericalCheck', 'NumericalInstabilityError',
           'NumericalStabilityWarning', 'ParameterSensitivity', 'ParameterUncertainty',
           'ReactionStepWarning', 'ReactionTable', 'Recorder', 'Reservoir', 'StepReport', 'StepState',
           'TotalFlux', 'TransportStabilityWarning', 'UnusedNameWarning', '__version__', 'plot', 'stretched_grid']
_SUBMODULES = frozenset({'plot'})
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
    """Load model classes and the plot submodule on demand so utility imports stay lightweight."""
    if name in _SUBMODULES:
        value = _import_module(f'.{name}', __name__)
    elif name in _EXPORT_MODULES:
        value = getattr(_import_module(_EXPORT_MODULES[name], __name__), name)
    else:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
