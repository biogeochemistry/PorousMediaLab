"""Labelled export of stored model results to xarray and pandas.

Each export function loads its dependency on demand and returns copies of
the stored results.
"""
from importlib import import_module
import numbers

import numpy as np

_EXTRA_HINT = {'xarray': ' (or pip install "porousmedialab[export]")'}
_UNIT_ATTRS = ('units_length', 'units_time', 'units_concentration')


def _require(package, method):
    try:
        return import_module(package)
    except ImportError as error:
        raise ImportError(
            f"{method}() requires the optional package '{package}'. "
            f"Install it with: pip install {package}{_EXTRA_HINT.get(package, '')}") from error


def _units_attr(unit):
    return {} if unit is None else {'units': unit}


def _concentrations(model):
    stored = {name: record['concentration'] for name, record in model.species.items()
              if name != 'TIME'}
    stored.update({name: record['concentration']
                   for name, record in vars(model).get('diagnostics', {}).items()})
    return stored


def _variables(model):
    """Yield (name, kind, stored (N, T) array, attrs) in export order."""
    from porousmedialab.plotter import _concentration_unit, _rate_unit

    diagnostics = vars(model).get('diagnostics', {})
    for name, values in _concentrations(model).items():
        kind = 'diagnostic' if name in diagnostics else 'species'
        yield name, kind, values, _units_attr(_concentration_unit(model, name))
    rate_unit = _units_attr(_rate_unit(model))
    reactions = vars(model).get('_reactions', {})
    for name, values in model.estimated_rates.items():
        expression = {'expression': str(model.rates[name])} if name in model.rates else {}
        if name in reactions:
            expression['equation'] = reactions[name].equation
        yield name, 'rate', values, {**expression, **rate_unit}


def _attr_value(value):
    """Numbers and 0-D/1-D numeric arrays as values, anything else as str (as in HDF5)."""
    if isinstance(value, (bool, np.bool_)):
        return str(value)
    if isinstance(value, numbers.Real):
        return value.item() if isinstance(value, np.generic) else value
    if isinstance(value, np.ndarray) and value.dtype.kind in 'iuf' and value.ndim <= 1:
        return value.item() if value.ndim == 0 else value.copy()
    return str(value)


def _dataset_attrs(model):
    attrs = {f'units_{key}': value for key, value in model.units.items()}
    for name, value in model.constants.items():
        if name in _UNIT_ATTRS:
            raise ValueError(f"Constant {name!r} has the name of a unit attribute. "
                             "Rename the constant to export the model.")
        attrs[name] = _attr_value(value)
    return attrs


def _coordinate_attrs(model, axis):
    from porousmedialab.plotter import _unit

    attrs = {'time': {'long_name': 'Time', **_units_attr(_unit(model, 'time'))}}
    if axis == 'x':
        attrs['x'] = {'long_name': 'Depth', **_units_attr(_unit(model, 'length'))}
    elif axis == 'cell':
        attrs['cell'] = {'long_name': 'Cell'}
    return attrs


def _check_names(variables, coordinates):
    kinds = {}
    for name, kind, *_ in variables:
        if name in coordinates:
            raise ValueError(f"Cannot export {kind} {name!r}: the name is used by the "
                             f"{name!r} coordinate. Rename the {kind}.")
        if name in kinds:
            raise ValueError(f"Cannot export {name!r}: it is both a {kinds[name]} and a {kind}. "
                             f"Rename one of them.")
        kinds[name] = kind


def to_xarray(model):
    xr = _require('xarray', 'to_xarray')
    axis, axis_values = model._export_axis()
    dims = ('time',) if axis is None else (axis, 'time')
    coordinate_attrs = _coordinate_attrs(model, axis)
    variables = list(_variables(model))
    _check_names(variables, coordinate_attrs)
    dataset_attrs = _dataset_attrs(model)
    data_vars = {}
    for name, kind, values, attrs in variables:
        values = values[0] if axis is None else values
        data_vars[name] = (dims, np.array(values, copy=True), {'kind': kind, **attrs})
    coords = {'time': ('time', model.time.copy(), coordinate_attrs['time'])}
    if axis is not None:
        coords[axis] = (axis, axis_values, coordinate_attrs[axis])
    return xr.Dataset(data_vars, coords=coords, attrs=dataset_attrs)


def _requested_names(species):
    names = [species] if isinstance(species, str) else species
    try:
        names = list(dict.fromkeys(names))
    except TypeError:
        raise TypeError(f"species must be a name or an iterable of names, got {species!r}") from None
    if not names:
        raise ValueError("species selection is empty")
    return names


def _species_selection(model, available, species):
    if species is None:
        return list(available)
    names = _requested_names(species)
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"species must be a name or an iterable of names, got {name!r}")
        if name not in available:
            hint = (" It is a rate; rates are exported by to_xarray()."
                    if name in model.estimated_rates or name in model.rates else "")
            raise ValueError(f"Unknown species {name!r}.{hint} "
                             f"Available: {', '.join(available) or 'none'}")
    return names


def _real_number(value):
    return isinstance(value, numbers.Real) and not isinstance(value, bool)


def _selector_values(selector, name):
    if isinstance(selector, np.ndarray):
        values = selector
        numeric = values.dtype.kind in 'iuf'
    else:
        # Inspect the original elements before NumPy can coerce booleans to numbers.
        values = np.asarray(selector, dtype=object)
        numeric = all(_real_number(value) for value in values.flat)
    if not numeric or values.ndim > 1:
        raise TypeError(f"{name} must be a real number or a sequence of real numbers, "
                        f"got {selector!r}")
    values = values.astype(float).reshape(-1)
    if values.size == 0:
        raise ValueError(f"{name} selection is empty")
    if not np.isfinite(values).all():
        raise ValueError(f"{name} must be finite, got {selector!r}")
    return values


def _check_range(grid, values, name):
    """Allow half a grid step beyond either end of the grid."""
    pad_low = (grid[1] - grid[0]) / 2 if grid.size > 1 else 0.0
    pad_high = (grid[-1] - grid[-2]) / 2 if grid.size > 1 else 0.0
    outside = values[(values < grid[0] - pad_low) | (values > grid[-1] + pad_high)]
    if outside.size:
        raise ValueError(f"{name}={outside[0]:g} is outside the model grid "
                         f"{grid[0]:g} to {grid[-1]:g}")


def _nearest(grid, selector, name):
    """Sorted unique indices of the grid nodes nearest to selector (ties to the lower node)."""
    if selector is None:
        return np.arange(grid.size)
    values = _selector_values(selector, name)
    _check_range(grid, values, name)
    if grid.size == 1:
        return np.zeros(1, dtype=int)
    upper = np.clip(np.searchsorted(grid, values), 1, grid.size - 1)
    lower = upper - 1
    index = np.where(values - grid[lower] <= grid[upper] - values, lower, upper)
    return np.unique(index)


def to_dataframe(model, species=None, *, x=None, time=None):
    pd = _require('pandas', 'to_dataframe')
    stored = _concentrations(model)
    names = _species_selection(model, stored, species)
    axis, axis_values = model._export_axis()
    if x is not None and axis != 'x':
        raise ValueError(f"{type(model).__name__} has no x coordinate; x must be None")
    time_index = _nearest(model.time, time, 'time')
    node_index = np.arange(model.N) if axis != 'x' else _nearest(axis_values, x, 'x')
    rows = time_index.size * node_index.size
    columns = {'time': np.tile(np.repeat(model.time[time_index], node_index.size), len(names))}
    if axis is not None:
        columns[axis] = np.tile(axis_values[node_index], time_index.size * len(names))
    columns['species'] = np.repeat(np.array(names, dtype=object), rows)
    selection = np.ix_(node_index, time_index)
    blocks = [stored[name][selection].T.ravel() for name in names]
    columns['value'] = np.concatenate(blocks) if blocks else np.empty(0)
    return pd.DataFrame(columns)
