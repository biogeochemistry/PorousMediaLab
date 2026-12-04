"""Public PorousMediaLab API."""
from importlib import import_module as _import_module
from importlib.metadata import PackageNotFoundError as _PackageNotFoundError
from importlib.metadata import version as _version

try:
    __version__ = _version('porousmedialab')
except _PackageNotFoundError:
    # Keep the source-tree fallback in sync with pyproject.toml.
    __version__ = '4.12.0'

__all__ = ['Batch', 'Calibrator', 'Column', 'NegativeConcentrationError',
           'StepReport', 'StepState', '__version__']
_EXPORT_MODULES = {'Batch': '.batch', 'Calibrator': '.calibrator', 'Column': '.column',
                   'NegativeConcentrationError': '.lab', 'StepReport': '.lab', 'StepState': '.lab'}


def __getattr__(name):
    """Load model classes on demand so utility imports stay lightweight."""
    if name not in _EXPORT_MODULES:
        raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
    value = getattr(_import_module(_EXPORT_MODULES[name], __name__), name)
    globals()[name] = value
    return value


def __dir__():
    return sorted(set(globals()) | set(__all__))
