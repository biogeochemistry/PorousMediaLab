"""Labelled export of stored model results to xarray and pandas.

Each export function loads its dependency on demand and returns copies of
the stored results.
"""
from importlib import import_module
import numbers

import numpy as np

from porousmedialab.units import per as _per_unit

_EXTRA_HINT = {
    'xarray': ' (or pip install "porousmedialab[export]")',
    'h5netcdf': ' (or pip install "porousmedialab[export]")',
}
_UNIT_ATTRS = ('units_length', 'units_time', 'units_concentration')
_DATAFRAME_INCLUDES = ('species', 'rates', 'all')


def _require(package, method):
    try:
        return import_module(package)
    except ImportError as error:
        raise ImportError(
            f"{method}() requires the optional package '{package}'. "
            f"Install it with: pip install {package}{_EXTRA_HINT.get(package, '')}") from error


def _require_bool(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be True or False, got {value!r}")
    return bool(value)


def _model_unit(model, key):
    return (getattr(model, 'units', None) or {}).get(key)


def _concentration_unit(model, name):
    if name in ('Temperature', 'pH'):
        return None
    return _model_unit(model, 'concentration')


def _rate_unit(model):
    return _per_unit(_model_unit(model, 'concentration'), _model_unit(model, 'time'))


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


def _dataset_attrs(model, *, cf_metadata=False):
    attrs = {f'units_{key}': value for key, value in model.units.items()}
    for name, value in model.constants.items():
        if name in _UNIT_ATTRS:
            raise ValueError(f"Constant {name!r} has the name of a unit attribute. "
                             "Rename the constant to export the model.")
        if cf_metadata and name == 'pml_version':
            raise ValueError("Constant 'pml_version' has the name of a metadata attribute. "
                             "Rename the constant to export the model with cf_metadata=True.")
        attrs[name] = _attr_value(value)
    if cf_metadata:
        import porousmedialab
        attrs['pml_version'] = porousmedialab.__version__
    return attrs


def _apply_cf_coordinate_attrs(coordinate_attrs, axis):
    attrs = {name: dict(values) for name, values in coordinate_attrs.items()}
    attrs['time']['axis'] = 'T'
    if axis == 'x' and 'x' in attrs:
        attrs['x']['axis'] = 'Z'
        attrs['x']['positive'] = 'down'
        attrs['x']['standard_name'] = 'depth'
    return attrs


def _coordinate_attrs(model, axis, *, cf_metadata=False):
    attrs = {'time': {'long_name': 'Time', **_units_attr(_model_unit(model, 'time'))}}
    if axis == 'x':
        attrs['x'] = {'long_name': 'Depth', **_units_attr(_model_unit(model, 'length'))}
    elif axis == 'cell':
        attrs['cell'] = {'long_name': 'Cell'}
    return _apply_cf_coordinate_attrs(attrs, axis) if cf_metadata else attrs


def _grid_coords(porosity, control_volumes, N, length_unit):
    coords = {}
    if porosity is not None:
        por_values = np.array(np.broadcast_to(porosity, (N,)), dtype=np.float64, copy=True)
        coords['porosity'] = ('x', por_values, {'long_name': 'Porosity'})
    cv_values = np.array(control_volumes, dtype=np.float64, copy=True)
    cv_attrs = {'long_name': 'Control volume width', **_units_attr(length_unit)}
    coords['control_volumes'] = ('x', cv_values, cv_attrs)
    return coords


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


def _build_dataset(xr, times, axis, axis_values, variables, coordinate_attrs, dataset_attrs, grid_coords=None):
    coord_names = set(coordinate_attrs) | (set(grid_coords) if grid_coords else set())
    _check_names(variables, coord_names)
    dims = ('time',) if axis is None else (axis, 'time')
    data_vars = {}
    for name, kind, values, attrs in variables:
        array = values[0] if axis is None else values
        data_vars[name] = (dims, np.array(array, copy=True), {'kind': kind, **attrs})
    coords = {'time': ('time', np.array(times, copy=True), coordinate_attrs['time'])}
    if axis is not None:
        coords[axis] = (axis, np.array(axis_values, copy=True), coordinate_attrs[axis])
    if grid_coords:
        coords.update(grid_coords)
    return xr.Dataset(data_vars, coords=coords, attrs=dataset_attrs)


def to_xarray(model, *, cf_metadata=False, include_grid=False):
    """Export stored results of a history model to an ``xarray.Dataset``.

    Args:
        model (Batch | Column): Solved history-mode model.
        cf_metadata (bool): If True, append CF-style coordinate attributes and
            ``pml_version`` dataset metadata.
        include_grid (bool): If True on a ``Column``, attach ``porosity`` (when
            defined) and ``control_volumes`` as coordinates on ``x``.

    Returns:
        xarray.Dataset: Copy of stored model results.
    """
    xr = _require('xarray', 'to_xarray')
    cf_metadata = _require_bool(cf_metadata, 'cf_metadata')
    include_grid = _require_bool(include_grid, 'include_grid')
    axis, axis_values = model._export_axis()
    if include_grid and axis != 'x':
        raise ValueError("include_grid=True requires a Column; Batch has no spatial grid")
    coordinate_attrs = _coordinate_attrs(model, axis, cf_metadata=cf_metadata)
    grid_coords = (_grid_coords(model.porosity, model.control_volumes, model.N, _model_unit(model, 'length'))
                   if include_grid else None)
    variables = list(_variables(model))
    dataset_attrs = _dataset_attrs(model, cf_metadata=cf_metadata)
    return _build_dataset(xr, model.time, axis, axis_values, variables,
                          coordinate_attrs, dataset_attrs, grid_coords)


def to_netcdf(model, path, **kwargs):
    """Write a history model's CF-style ``xarray.Dataset`` to a NetCDF file.

    Defaults ``engine`` to ``'h5netcdf'`` so int64 coordinates are preserved in
    a NETCDF4/HDF5 container. Pass an explicit ``engine`` keyword argument to
    use another xarray backend.

    Args:
        model (Batch | Column): Solved history-mode model.
        path (str | os.PathLike): Destination NetCDF path.
        **kwargs: Extra keyword arguments forwarded to
            ``xarray.Dataset.to_netcdf()``.

    Returns:
        None: Matches ``xarray.Dataset.to_netcdf()`` for path targets.
    """
    _require('xarray', 'to_netcdf')
    kwargs.setdefault('engine', 'h5netcdf')
    if kwargs['engine'] == 'h5netcdf':
        _require('h5netcdf', 'to_netcdf')
    ds = to_xarray(model, cf_metadata=True)
    return ds.to_netcdf(path, **kwargs)


def _requested_names(species):
    names = [species] if isinstance(species, str) else species
    try:
        names = list(dict.fromkeys(names))
    except TypeError:
        raise TypeError(f"species must be a name or an iterable of names, got {species!r}") from None
    if not names:
        raise ValueError("species selection is empty")
    return names


def _validate_name_strings(names):
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"species must be a name or an iterable of names, got {name!r}")


def _species_selection(model, available, species):
    if species is None:
        return list(available)
    names = _requested_names(species)
    _validate_name_strings(names)
    for name in names:
        if name not in available:
            hint = (" It is a rate; rates are exported by to_xarray()."
                    if name in model.estimated_rates or name in model.rates else "")
            raise ValueError(f"Unknown species {name!r}.{hint} "
                             f"Available: {', '.join(available) or 'none'}")
    return names


def _rate_selection(stored_conc, stored_rates, species):
    if species is None:
        return list(stored_rates)
    names = _requested_names(species)
    _validate_name_strings(names)
    for name in names:
        if name not in stored_rates:
            hint = " It is a species; use include='species' or include='all'." if name in stored_conc else ""
            raise ValueError(f"Unknown rate {name!r}.{hint} "
                             f"Available: {', '.join(stored_rates) or 'none'}")
    return names


def _all_selection(available, species):
    if species is None:
        return list(available)
    names = _requested_names(species)
    _validate_name_strings(names)
    for name in names:
        if name not in available:
            raise ValueError(f"Unknown name {name!r}. Available: {', '.join(available) or 'none'}")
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


def _all_dataframe_items(model, stored_conc, diagnostics, stored_rates, species):
    for name in stored_rates:
        if name in stored_conc:
            kind = 'diagnostic' if name in diagnostics else 'species'
            raise ValueError(f"Cannot export {name!r}: it is both a {kind} and a rate. Rename one of them.")
    combined = {}
    for name, arr in stored_conc.items():
        kind = 'diagnostic' if name in diagnostics else 'species'
        combined[name] = (arr, kind, _concentration_unit(model, name))
    rate_u = _rate_unit(model)
    for name, arr in stored_rates.items():
        combined[name] = (arr, 'rate', rate_u)
    names = _all_selection(combined, species)
    return [(name, *combined[name]) for name in names]


def _select_dataframe_items(model, species, include):
    stored_conc = _concentrations(model)
    diagnostics = vars(model).get('diagnostics', {})
    stored_rates = model.estimated_rates
    if include == 'species':
        names = _species_selection(model, stored_conc, species)
        return [(name, stored_conc[name], 'diagnostic' if name in diagnostics else 'species',
                 _concentration_unit(model, name)) for name in names]
    if include == 'rates':
        names = _rate_selection(stored_conc, stored_rates, species)
        rate_u = _rate_unit(model)
        return [(name, stored_rates[name], 'rate', rate_u) for name in names]
    return _all_dataframe_items(model, stored_conc, diagnostics, stored_rates, species)


def _build_dataframe(pd, times, axis, axis_values, N, owner_name, items, *, x, time, include_kind, include_units):
    if x is not None and axis != 'x':
        raise ValueError(f"{owner_name} has no x coordinate; x must be None")
    time_index = _nearest(times, time, 'time')
    node_index = np.arange(N) if axis != 'x' else _nearest(axis_values, x, 'x')
    rows = time_index.size * node_index.size
    names = [item[0] for item in items]
    columns = {'time': np.tile(np.repeat(times[time_index], node_index.size), len(names))}
    if axis is not None:
        columns[axis] = np.tile(axis_values[node_index], time_index.size * len(names))
    columns['species'] = np.repeat(np.array(names, dtype=object), rows)
    _append_dataframe_values(pd, columns, items, node_index, time_index, rows, include_kind, include_units)
    return pd.DataFrame(columns)


def _append_dataframe_values(pd, columns, items, node_index, time_index, rows, include_kind, include_units):
    if include_kind:
        columns['kind'] = np.repeat(np.array([item[2] for item in items], dtype=object), rows)
    selection = np.ix_(node_index, time_index)
    blocks = [item[1][selection].T.ravel() for item in items]
    columns['value'] = np.concatenate(blocks) if blocks else np.empty(0)
    if include_units:
        unit_vals = np.repeat(np.array([item[3] for item in items], dtype=object), rows)
        columns['unit'] = pd.Series(unit_vals, dtype=object)


def to_dataframe(model, species=None, *, x=None, time=None, include='species', units=False):
    """Export stored results of a history model as a long ``pandas.DataFrame``.

    Args:
        model (Batch | Column): Solved history-mode model.
        species (str | Iterable[str] | None): Optional subset of names to
            include in requested order.
        x (float | Sequence[float] | None): Nearest depth node selector
            (Column only).
        time (float | Sequence[float] | None): Nearest time node selector.
        include (str): ``'species'``, ``'rates'``, or ``'all'``.
        units (bool): If True, append a trailing ``unit`` column.

    Returns:
        pandas.DataFrame: Long-format table of stored results.
    """
    pd = _require('pandas', 'to_dataframe')
    if not isinstance(include, str) or include not in _DATAFRAME_INCLUDES:
        raise ValueError(f"include must be 'species', 'rates' or 'all', got {include!r}")
    units = _require_bool(units, 'units')
    items = _select_dataframe_items(model, species, include)
    axis, axis_values = model._export_axis()
    return _build_dataframe(pd, model.time, axis, axis_values, model.N, type(model).__name__, items,
                            x=x, time=time, include_kind=include != 'species', include_units=units)
