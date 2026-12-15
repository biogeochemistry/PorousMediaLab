"""Publication-quality Matplotlib plotting for PorousMediaLab models.

All plotting functions operate through Matplotlib ``Axes`` methods without
mutating global ``rcParams``, never call ``plt.show()``, and require only
NumPy and Matplotlib (no pandas, seaborn, or xarray).
"""

import math
import numbers
import warnings

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

from porousmedialab import (
    _plotutil,
    diagnostics as _diagnostics_mod,
    lab as _lab_mod,
    recorder as _recorder_mod,
    units as _units_mod,
)

__all__ = [
    'boundary_fluxes',
    'budget',
    'closure',
    'fit',
    'panel',
    'pathways',
    'profiles',
    'style',
    'time_depth',
    'timeseries',
]

_STYLES = {
    'paper': {
        'figure.figsize': (3.5, 2.6),
        'figure.dpi': 150,
        'savefig.dpi': 300,
        'savefig.bbox': 'tight',
        'font.size': 8,
        'axes.titlesize': 9,
        'axes.labelsize': 8,
        'legend.fontsize': 7,
        'xtick.labelsize': 7,
        'ytick.labelsize': 7,
        'lines.linewidth': 1.2,
        'lines.markersize': 4,
        'axes.grid': True,
        'grid.linewidth': 0.3,
        'grid.alpha': 0.5,
    },
    'talk': {
        'figure.figsize': (6.4, 4.8),
        'font.size': 14,
        'axes.titlesize': 16,
        'axes.labelsize': 14,
        'legend.fontsize': 12,
        'xtick.labelsize': 12,
        'ytick.labelsize': 12,
        'lines.linewidth': 2.0,
        'lines.markersize': 7,
        'axes.grid': True,
        'grid.linewidth': 0.5,
        'grid.alpha': 0.5,
    },
}

_PANEL_KINDS = ('profiles', 'time_depth', 'timeseries')
_BUDGET_SCOPES = ('sediment', 'reservoir', 'combined')
_FLUX_SIDES = ('top', 'bottom', 'both')
_FLUX_DIRECTIONS = ('out', 'in')
_ADAPTIVE_METHODS = ('scipy', 'scipy_sequential', 'batched_stiff')


def _is_lab(source):
    return isinstance(source, _lab_mod.Lab) and type(source) is not _lab_mod.Lab


def _is_recorder(source):
    return isinstance(source, _recorder_mod.Recorder)


def _source_kind(source):
    if _is_recorder(source):
        return 'column' if source.x is not None else 'batch'
    return 'column' if source._export_axis()[0] == 'x' else 'batch'


def _validate_source(source, func, *, allow_batch=False, allow_streaming=False):
    expected = 'a Batch, Column or Recorder' if allow_batch else 'a Column or a Recorder of a Column'
    if not (_is_lab(source) or _is_recorder(source)):
        raise TypeError(f"plot.{func}() expects {expected}, got {type(source).__name__}")
    kind = _source_kind(source)
    if not allow_batch and kind != 'column':
        raise ValueError(f"plot.{func}() needs a Column, got a Batch")
    if _is_lab(source) and getattr(source, 'streaming', False) and not allow_streaming:
        raise RuntimeError(
            f"plot.{func}() needs stored results, but this model has streaming=True. "
            "Record the run with porousmedialab.Recorder and pass the Recorder"
        )
    return kind


def _require_bool(value, option):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{option} must be True or False, got {value!r}")
    return bool(value)


def _require_ax(ax):
    if ax is not None and not isinstance(ax, matplotlib.axes.Axes):
        raise TypeError(f"ax must be a matplotlib Axes or None, got {type(ax).__name__}")
    return ax


def _ensure_ax(ax):
    if ax is not None:
        return ax
    _, new_ax = plt.subplots(constrained_layout=True)
    return new_ax


def _maybe_legend(ax, artists):
    if artists:
        ax.legend()


def _require_positive_int(value, option):
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{option} must be a positive integer, got {value!r}")
    return int(value)


def _require_species_str(species):
    if not isinstance(species, str):
        raise TypeError(f"species must be a name, got {species!r}")
    return species


def _parse_selection(selection, *, param='species'):
    names = [selection] if isinstance(selection, str) else selection
    try:
        names = list(dict.fromkeys(names))
    except TypeError:
        raise TypeError(f"{param} must be a name or an iterable of names, got {selection!r}") from None
    if not names:
        raise ValueError(f"{param} selection is empty")
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"{param} must be a name or an iterable of names, got {name!r}")
    return names


def _optional_selection(selection, *, param='species'):
    return None if selection is None else _parse_selection(selection, param=param)


def _select_from(selection, available, *, param='species', unknown_label='species'):
    if selection is None:
        if not available:
            raise ValueError(f"{param} selection is empty")
        return list(available)
    names = _parse_selection(selection, param=param)
    avail_set = set(available)
    for name in names:
        if name not in avail_set:
            raise ValueError(
                f"Unknown {unknown_label} {name!r}. Available: {', '.join(available) or 'none'}"
            )
    return names


def _profile_names(source):
    if _is_recorder(source):
        return list(source.species)
    names = [name for name in source.species if name != 'TIME']
    names.extend(vars(source).get('diagnostics', {}))
    return names


def _profile_values(source, name):
    if _is_recorder(source):
        return source.concentration(name)
    if name in source.species:
        return np.asarray(source.species[name]['concentration'], dtype=np.float64)
    return np.asarray(vars(source).get('diagnostics', {})[name]['concentration'], dtype=np.float64)


def _require_profile_species(source, species):
    name = _require_species_str(species)
    names = _profile_names(source)
    if name not in names:
        raise ValueError(f"Unknown species {name!r}. Available: {', '.join(names) or 'none'}")
    return name


def _fmt_label(base, unit):
    return base if unit is None else f'{base}, {unit}'


def _time_spec(source, time_unit):
    declared = _plotutil._unit(source, 'time')
    if time_unit is None:
        return declared, None, 1.0
    if declared is None:
        raise ValueError(
            f"time_unit={time_unit!r} needs a declared model time unit, "
            "for example units={'time': 'yr'}"
        )
    _units_mod.convert(1.0, declared, time_unit)
    rate_factor = _units_mod.convert(1.0, f'1/{declared}', f'1/{time_unit}')
    return time_unit, declared, rate_factor


def _convert_time(values, declared, target):
    if declared is None:
        return np.asarray(values, dtype=np.float64)
    return np.asarray(_units_mod.convert(values, declared, target), dtype=np.float64)


def _depth_spec(source, depth_unit):
    declared = _plotutil._unit(source, 'length')
    if depth_unit is None:
        return declared, None
    if declared is None:
        raise ValueError(
            f"depth_unit={depth_unit!r} needs a declared model length unit, "
            "for example units={'length': 'cm'}"
        )
    _units_mod.convert(1.0, declared, depth_unit)
    return depth_unit, declared


def _convert_depth(values, declared, target):
    if declared is None:
        return np.asarray(values, dtype=np.float64)
    return np.asarray(_units_mod.convert(values, declared, target), dtype=np.float64)


def _amount_unit(source, is_batch):
    conc = _plotutil._unit(source, 'concentration')
    if is_batch:
        return conc
    return _units_mod.join(_plotutil._unit(source, 'length'), conc)


def _require_batch_cell(cell, n_cells):
    if (isinstance(cell, (bool, np.bool_))
            or not isinstance(cell, (int, np.integer))
            or not (0 <= int(cell) < n_cells)):
        raise ValueError(f"cell must be an integer in [0, {n_cells}), got {cell!r}")
    return int(cell)


def _reject_column_cell(cell, message):
    if isinstance(cell, (bool, np.bool_)) or cell != 0:
        raise ValueError(message)


def _coordinate_list(values, coordinate):
    if isinstance(values, (bool, np.bool_)):
        raise ValueError(f"{coordinate} must be a number or sequence of numbers, got {values!r}")
    if isinstance(values, numbers.Real):
        return [float(values)]
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{coordinate} must be a number or sequence of numbers, got {values!r}")
    try:
        items = list(values)
    except TypeError:
        raise ValueError(f"{coordinate} must be a number or sequence of numbers, got {values!r}") from None
    result = []
    for item in items:
        if isinstance(item, (bool, np.bool_)) or not isinstance(item, numbers.Real):
            raise ValueError(f"{coordinate} must be a number or sequence of numbers, got {item!r}")
        result.append(float(item))
    return result


def _contours_array(contours):
    try:
        arr = np.asarray(contours)
    except Exception:
        return None
    if arr.ndim != 1 or arr.size == 0 or arr.dtype.kind not in ('i', 'u', 'f'):
        return None
    return arr if np.all(np.isfinite(arr)) else None


def _validate_contours(contours):
    msg = f"contours must be None, a positive integer or a sequence of levels, got {contours!r}"
    if contours is None:
        return None
    if isinstance(contours, (bool, np.bool_, str, bytes)):
        raise ValueError(msg)
    if isinstance(contours, (int, np.integer)):
        if int(contours) < 1:
            raise ValueError(msg)
        return int(contours)
    arr = _contours_array(contours)
    if arr is None:
        raise ValueError(msg)
    return arr


def _color_limits(values, robust, symmetric):
    finite = values[np.isfinite(values)]
    if finite.size == 0:
        return None, None
    if robust:
        lo, hi = (float(v) for v in np.percentile(finite, [2, 98]))
    elif symmetric:
        lo, hi = float(np.min(finite)), float(np.max(finite))
    else:
        return None, None
    if symmetric:
        lim = max(abs(lo), abs(hi))
        return -lim, lim
    return lo, hi


def time_depth(
    source,
    species,
    *,
    ax=None,
    time_unit=None,
    depth_unit=None,
    robust=False,
    symmetric=False,
    cmap=None,
    norm=None,
    contours=None,
    colorbar=True,
):
    """Plot a 2-D depth-versus-time heatmap for a Column species or diagnostic.

    Depth is positive and drawn downward via ``ax.yaxis.set_inverted(True)``.
    Uses ``pcolormesh(..., shading='nearest')`` so stretched grids are rendered
    without distortion and NaN entries remain masked.

    Args:
        source (Column | Recorder): History Column or Recorder of a Column.
        species (str): Species or acid-base diagnostic name.
        ax (matplotlib.axes.Axes | None): Target Axes; creates a new figure when None.
        time_unit (str | None): Optional target unit for the time axis.
        depth_unit (str | None): Optional target unit for the depth axis.
        robust (bool): If True, clip colour limits to the 2nd and 98th finite percentiles.
        symmetric (bool): If True, centre colour limits around zero and default cmap to ``'RdBu_r'``.
        cmap (str | Colormap | None): Colormap override.
        norm (matplotlib.colors.Normalize | None): Explicit normalization; mutually exclusive
            with ``robust=True`` and ``symmetric=True``.
        contours (int | Sequence[float] | None): Optional overlay contour count or levels.
        colorbar (bool): If True, attach a colorbar labelled with the species and unit.

    Returns:
        matplotlib.axes.Axes: The Axes drawn into.
    """
    ax = _require_ax(ax)
    robust = _require_bool(robust, 'robust')
    symmetric = _require_bool(symmetric, 'symmetric')
    colorbar = _require_bool(colorbar, 'colorbar')
    _validate_source(source, 'time_depth', allow_batch=False, allow_streaming=False)
    name = _require_profile_species(source, species)
    if norm is not None and (robust or symmetric):
        raise ValueError("norm cannot be combined with robust=True or symmetric=True; set the limits on the norm")
    levels = _validate_contours(contours)
    t_unit, t_decl, _ = _time_spec(source, time_unit)
    d_unit, d_decl = _depth_spec(source, depth_unit)

    z = _profile_values(source, name)
    t_raw = source.time
    if t_raw.size < 2:
        raise ValueError("time_depth() needs at least two stored times")
    t = _convert_time(t_raw, t_decl, t_unit)
    x = _convert_depth(source.x, d_decl, d_unit)

    resolved_cmap = ('RdBu_r' if symmetric else 'viridis') if cmap is None else cmap
    mesh_kw = {'shading': 'nearest', 'cmap': resolved_cmap}
    if norm is not None:
        mesh_kw['norm'] = norm
    else:
        vmin, vmax = _color_limits(z, robust, symmetric)
        mesh_kw['vmin'] = vmin
        mesh_kw['vmax'] = vmax

    ax = _ensure_ax(ax)
    mesh = ax.pcolormesh(t, x, z, **mesh_kw)
    if levels is not None:
        ax.contour(t, x, z, levels=levels, colors='k', linewidths=0.5)
    val_unit = _plotutil._concentration_unit(source, name)
    if colorbar:
        ax.figure.colorbar(mesh, ax=ax, label=_fmt_label(name, val_unit))
    ax.set_xlabel(_fmt_label('Time', t_unit))
    ax.set_ylabel(_fmt_label('Depth', d_unit))
    ax.set_title(name)
    ax.yaxis.set_inverted(True)
    return ax


def _streaming_live_profile(model, name):
    if name in model.profiles:
        return np.asarray(model.profiles[name], dtype=np.float64)
    return np.asarray(vars(model).get('diagnostics', {})[name]['concentration'][:, -1], dtype=np.float64)


def profiles(source, species, *, times=None, ax=None, depth_unit=None):
    """Plot depth profiles of a Column species or diagnostic at selected times.

    Depth is positive and drawn downward via ``ax.yaxis.set_inverted(True)``.
    Streaming Columns support ``times=None`` to inspect the current profile.

    Args:
        source (Column | Recorder): History Column, streaming Column, or Column Recorder.
        species (str): Species or acid-base diagnostic name.
        times (float | Sequence[float] | None): Times to sample (nearest stored time).
            Defaults to up to 5 evenly spaced stored times, or the current profile
            for a streaming Column.
        ax (matplotlib.axes.Axes | None): Target Axes; creates a new figure when None.
        depth_unit (str | None): Optional target unit for the depth axis.

    Returns:
        matplotlib.axes.Axes: The Axes drawn into.
    """
    ax = _require_ax(ax)
    _validate_source(source, 'profiles', allow_batch=False, allow_streaming=True)
    name = _require_profile_species(source, species)
    d_unit, d_decl = _depth_spec(source, depth_unit)
    t_unit = _plotutil._unit(source, 'time')
    x = _convert_depth(source.x, d_decl, d_unit)

    if _is_lab(source) and getattr(source, 'streaming', False):
        if times is not None:
            raise ValueError(
                "A streaming model holds only its current profile; "
                "record the run with porousmedialab.Recorder to plot other times"
            )
        series_list = [(_streaming_live_profile(source, name), float(source.current_time))]
    else:
        z = _profile_values(source, name)
        t_arr = source.time
        if times is None:
            indices = _plotutil._default_sample_indices(t_arr.size)
        else:
            req = _coordinate_list(times, 'Time')
            indices = [int(_plotutil._nearest_grid_index(t_arr, v, 'Time')) for v in req]
        series_list = [(z[:, idx], float(t_arr[idx])) for idx in indices]

    ax = _ensure_ax(ax)
    for col_data, t_val in series_list:
        lbl = f't = {t_val:g}' + (f' {t_unit}' if t_unit else '')
        ax.plot(col_data, x, label=lbl)
    val_unit = _plotutil._concentration_unit(source, name)
    ax.set_xlabel(_fmt_label(name, val_unit))
    ax.set_ylabel(_fmt_label('Depth', d_unit))
    ax.set_title(name)
    ax.yaxis.set_inverted(True)
    _maybe_legend(ax, series_list)
    return ax


def timeseries(source, species, *, depths=None, cell=0, ax=None, time_unit=None):
    """Plot concentration time series for a Batch cell or selected Column depths.

    Args:
        source (Batch | Column | Recorder): History model or Recorder.
        species (str): Species or acid-base diagnostic name.
        depths (float | Sequence[float] | None): Column depths to sample (nearest node).
            Defaults to up to 5 evenly spaced nodes. Must be None for a Batch.
        cell (int): Batch cell index in ``[0, N)`` (default 0). Must be 0 for a Column.
        ax (matplotlib.axes.Axes | None): Target Axes; creates a new figure when None.
        time_unit (str | None): Optional target unit for the time axis.

    Returns:
        matplotlib.axes.Axes: The Axes drawn into.
    """
    ax = _require_ax(ax)
    kind = _validate_source(source, 'timeseries', allow_batch=True, allow_streaming=False)
    name = _require_profile_species(source, species)
    t_unit, t_decl, _ = _time_spec(source, time_unit)

    if kind == 'column':
        _reject_column_cell(cell, "cell applies to a Batch; use depths= for a Column")
        x_arr = source.x
        x_unit = _plotutil._unit(source, 'length')
        z = _profile_values(source, name)
        if depths is None:
            indices = _plotutil._default_sample_indices(x_arr.size)
        else:
            req = _coordinate_list(depths, 'Depth')
            indices = [int(_plotutil._nearest_grid_index(x_arr, v, 'Depth')) for v in req]
        lines = [
            (z[idx], f'x = {float(x_arr[idx]):g}' + (f' {x_unit}' if x_unit else ''))
            for idx in indices
        ]
    else:
        if depths is not None:
            raise ValueError("depths applies to a Column; use cell= for a Batch")
        n_cells = source._N if _is_recorder(source) else int(source.N)
        cell_idx = _require_batch_cell(cell, n_cells)
        z = _profile_values(source, name)
        lbl = name if n_cells == 1 else f'{name}, cell {cell_idx}'
        lines = [(z[cell_idx], lbl)]

    t = _convert_time(source.time, t_decl, t_unit)
    ax = _ensure_ax(ax)
    for y_vals, lbl in lines:
        ax.plot(t, y_vals, label=lbl)
    val_unit = _plotutil._concentration_unit(source, name)
    ax.set_xlabel(_fmt_label('Time', t_unit))
    ax.set_ylabel(_fmt_label(name, val_unit))
    ax.set_title(name)
    _maybe_legend(ax, lines)
    return ax


def panel(source, species=None, *, kind='profiles', ncols=3, sharey=None, figsize=None, **kw):
    """Draw a multi-species grid of ``profiles``, ``time_depth``, or ``timeseries`` plots.

    All argument and source validation runs before any figure is created, so a
    failed call leaves ``plt.get_fignums()`` unchanged.

    Args:
        source (Batch | Column | Recorder): Source model or Recorder.
        species (str | Iterable[str] | None): Species subset in display order; defaults
            to every profile name of the source.
        kind (str): One of ``'profiles'``, ``'time_depth'``, or ``'timeseries'``.
        ncols (int): Maximum number of subplot columns (positive integer).
        sharey (bool | None): Share y axes across panels. Defaults to True for
            ``'profiles'`` and ``'time_depth'``, and False for ``'timeseries'``.
        figsize (tuple[float, float] | None): Optional ``(width, height)`` in inches.
        **kw: Extra keyword arguments forwarded to the underlying plot function.

    Returns:
        tuple[matplotlib.figure.Figure, numpy.ndarray]: Figure and 1-D object array
        of Axes in selection order.
    """
    if not isinstance(kind, str) or kind not in _PANEL_KINDS:
        raise ValueError(f"kind must be 'profiles', 'time_depth' or 'timeseries', got {kind!r}")
    ncols = _require_positive_int(ncols, 'ncols')
    if 'ax' in kw:
        raise TypeError("panel() creates its own axes; do not pass ax")
    if sharey is not None:
        sharey = _require_bool(sharey, 'sharey')

    allow_batch = kind == 'timeseries'
    allow_streaming = kind == 'profiles'
    _validate_source(source, 'panel', allow_batch=allow_batch, allow_streaming=allow_streaming)
    names = _select_from(species, _profile_names(source), param='species', unknown_label='species')

    n = len(names)
    c = min(ncols, n)
    r = math.ceil(n / c)
    resolved_sharey = (kind in ('profiles', 'time_depth')) if sharey is None else sharey
    fig, grid = plt.subplots(
        r, c,
        sharey=resolved_sharey,
        squeeze=False,
        figsize=figsize or (3.2 * c, 2.8 * r),
        constrained_layout=True,
    )
    fn = {'profiles': profiles, 'time_depth': time_depth, 'timeseries': timeseries}[kind]
    try:
        for idx, name in enumerate(names):
            fn(source, name, ax=grid.flat[idx], **kw)
        for extra in grid.flat[n:]:
            extra.remove()
    except Exception:
        plt.close(fig)
        raise
    return fig, np.array(list(grid.flat[:n]), dtype=object)


def _flux_data(source, species):
    if _is_recorder(source):
        t0 = source.ledger('t0')
        if t0.size == 0:
            raise ValueError("boundary_fluxes() needs at least one recorded step")
        avail = list(source.ledger_species)
        if species not in avail:
            raise ValueError(f"Unknown species {species!r}. Available: {', '.join(avail) or 'none'}")
        t1 = source.ledger('t1')
        width = source.ledger('dt')
        top = source.ledger('top_flux', species)
        bottom = source.ledger('bottom_flux', species)
        nl = source.ledger('nonlocal_', species)
        return t0, t1, width, top, bottom, nl

    phys = list(source._physical_species())
    if species not in phys:
        raise ValueError(f"Unknown species {species!r}. Available: {', '.join(phys) or 'none'}")
    if source.species[species].get('_water_flow'):
        raise ValueError(
            f"boundary_fluxes() does not support {species!r}, which follows a water flow; "
            "use Column.boundary_flux()"
        )
    if source.time.size < 2:
        raise ValueError("boundary_fluxes() needs at least one recorded step")
    flux = source.boundary_flux(species, slice(1, None))
    nl = source.nonlocal_exchange(species, slice(1, None))
    return source.time[:-1], source.time[1:], source.dt, flux.top_flux, flux.bottom_flux, nl


def _plot_step_or_cumulative(ax, x, values, width, *, rate, rate_factor, time_converted, label, **style_kw):
    if rate:
        means = values / width
        if time_converted:
            means = means * rate_factor
        y = np.concatenate(([means[0]], means))
        ax.plot(x, y, drawstyle='steps-pre', label=label, **style_kw)
    else:
        y = np.concatenate(([0.0], np.cumsum(values)))
        ax.plot(x, y, label=label, **style_kw)


def _flux_series(side, positive, include_nonlocal, top, bottom, nl):
    sign = 1.0 if positive == 'out' else -1.0
    has_nl = include_nonlocal and bool(np.any(nl != 0))
    series = []
    if side in ('top', 'both'):
        series.append(('top', sign * top))
        if has_nl:
            series.append(('nonlocal', sign * nl))
            series.append(('top + nonlocal', sign * (top + nl)))
    if side in ('bottom', 'both'):
        series.append(('bottom', sign * bottom))
    return series


def _flux_ylabel(source, side, positive, rate, t_unit):
    noun = {'top': 'SWI', 'bottom': 'Bottom', 'both': 'Boundary'}[side]
    quantity = 'flux' if rate else 'cumulative exchange'
    direction = 'positive out of sediment' if positive == 'out' else 'positive into sediment'
    amt_unit = _amount_unit(source, is_batch=False)
    y_unit = _units_mod.per(amt_unit, t_unit) if rate else amt_unit
    return f'{noun} {quantity} ({direction})' + (f', {y_unit}' if y_unit else '')


def boundary_fluxes(
    source,
    species,
    *,
    side='top',
    positive='out',
    include_nonlocal=True,
    rate=True,
    time_unit=None,
    ax=None,
):
    """Plot top, bottom, and nonlocal boundary fluxes or cumulative exchange.

    Boundary inputs (``Flux``, ``TotalFlux``) are positive into the column at
    both ends, whereas ledgers and ``Column.boundary_flux()`` are positive
    outward from the sediment. Pass ``positive='in'`` to plot a prescribed
    inward ``Flux`` with the sign entered by the user.

    Args:
        source (Column | Recorder): History Column or Column Recorder.
        species (str): Physical species name.
        side (str): ``'top'``, ``'bottom'``, or ``'both'``.
        positive (str): Sign convention, ``'out'`` (out of sediment) or ``'in'``.
        include_nonlocal (bool): Include nonlocal exchange and ``top + nonlocal``
            when nonzero and ``side`` includes the top boundary.
        rate (bool): If True, plot step-mean flux with ``steps-pre``; if False,
            plot cumulative exchange from zero.
        time_unit (str | None): Optional target unit for time and flux rate.
        ax (matplotlib.axes.Axes | None): Target Axes; creates a new figure when None.

    Returns:
        matplotlib.axes.Axes: The Axes drawn into.
    """
    ax = _require_ax(ax)
    include_nonlocal = _require_bool(include_nonlocal, 'include_nonlocal')
    rate = _require_bool(rate, 'rate')
    _validate_source(source, 'boundary_fluxes', allow_batch=False, allow_streaming=False)
    if not isinstance(side, str) or side not in _FLUX_SIDES:
        raise ValueError(f"side must be 'top', 'bottom' or 'both', got {side!r}")
    if not isinstance(positive, str) or positive not in _FLUX_DIRECTIONS:
        raise ValueError(f"positive must be 'out' or 'in', got {positive!r}")
    name = _require_species_str(species)
    t_unit, t_decl, rate_factor = _time_spec(source, time_unit)

    t0, t1, width, top, bottom, nl = _flux_data(source, name)
    series = _flux_series(side, positive, include_nonlocal, top, bottom, nl)
    x = _convert_time(np.concatenate(([t0[0]], t1)), t_decl, t_unit)

    ax = _ensure_ax(ax)
    for lbl, vals in series:
        _plot_step_or_cumulative(
            ax, x, vals, width,
            rate=rate, rate_factor=rate_factor, time_converted=t_decl is not None, label=lbl,
        )
    ax.set_ylabel(_flux_ylabel(source, side, positive, rate, t_unit))
    ax.set_xlabel(_fmt_label('Time', t_unit))
    ax.set_title(name)
    ax.axhline(0.0, color='0.5', linewidth=0.8)
    ax.legend()
    return ax


def _budget_terms(source, species, scope, cell_idx):
    def _col(term):
        arr = source.ledger(term, species)
        return arr[:, cell_idx] if arr.ndim == 2 else arr

    t0 = source.ledger('t0')
    t1 = source.ledger('t1')
    width = source.ledger('dt')
    mask = np.isfinite(_col('reservoir_delta')) if scope != 'sediment' else slice(None)

    t0, t1, width = t0[mask], t1[mask], width[mask]
    d = _col('inventory_end')[mask] - _col('inventory_start')[mask]
    top = _col('top_flux')[mask]
    bot = _col('bottom_flux')[mask]
    nl = _col('nonlocal_')[mask]
    rxn = _col('reaction_amounts')[mask]
    clp = _col('clamp_amounts')[mask]
    hnr = _col('henry_amounts')[mask]
    ab = _col('acid_base_amounts')[mask]

    if scope == 'sediment':
        change = ('inventory change', d)
        contribs = [
            ('top boundary', -top), ('bottom boundary', -bot), ('nonlocal exchange', -nl),
            ('reaction', rxn), ('clamp', clp), ('henry', hnr), ('acid-base', ab),
        ]
        residual = d + (top + bot) + nl - (rxn + clp + hnr + ab)
        return t0, t1, width, change, contribs, residual

    rdelta = _col('reservoir_delta')[mask]
    src = _col('reservoir_source')[mask]
    if scope == 'reservoir':
        change = ('reservoir change', rdelta)
        contribs = [('SWI flux', top), ('nonlocal exchange', nl), ('source', src)]
        residual = rdelta - (top + nl + src)
        return t0, t1, width, change, contribs, residual

    change = ('total change', d + rdelta)
    contribs = [
        ('bottom boundary', -bot), ('source', src),
        ('reaction', rxn), ('clamp', clp), ('henry', hnr), ('acid-base', ab),
    ]
    residual = d + rdelta + bot - (src + rxn + clp + hnr + ab)
    return t0, t1, width, change, contribs, residual


def _validate_budget_scope(source, species, scope):
    if scope == 'sediment':
        return
    res_species = [
        name for name in source.ledger_species
        if np.any(np.isfinite(source.ledger('reservoir_delta', name)))
    ]
    if not res_species:
        raise ValueError(
            f"scope={scope!r} requires a Column with a Reservoir top boundary; "
            "no recorded step has reservoir data"
        )
    if species not in res_species:
        raise ValueError(
            f"Species {species!r} has no Reservoir in any recorded step; scope={scope!r} needs one"
        )


def _validate_budget_inputs(source, species, scope, rate, time_unit, cell, ax):
    if not _is_recorder(source):
        raise TypeError(
            "plot.budget() needs the per-step ledger of a Recorder; history models keep only "
            "run totals. Use plot.closure(model) for the run balance"
        )
    ax = _require_ax(ax)
    rate = _require_bool(rate, 'rate')
    if not isinstance(scope, str) or scope not in _BUDGET_SCOPES:
        raise ValueError("scope must be 'sediment', 'reservoir' or 'combined'")
    name = _require_species_str(species)
    t_unit, t_decl, rate_factor = _time_spec(source, time_unit)
    is_batch = source.x is None
    if is_batch:
        cell_idx = _require_batch_cell(cell, source._N)
    else:
        _reject_column_cell(cell, "cell applies to a Batch")
        cell_idx = 0
    return ax, rate, name, t_unit, t_decl, rate_factor, is_batch, cell_idx


def _budget_ylabel(source, scope, rate, is_batch, t_unit):
    quantity = 'Step-mean rate' if rate else 'Cumulative amount'
    target = {
        'sediment': 'inventory' if is_batch else 'sediment',
        'reservoir': 'reservoir',
        'combined': 'sediment + reservoir',
    }[scope]
    amt_unit = _amount_unit(source, is_batch=is_batch)
    y_unit = _units_mod.per(amt_unit, t_unit) if rate else amt_unit
    return f'{quantity} (positive adds to {target})' + (f', {y_unit}' if y_unit else '')


def budget(source, species, *, scope='sediment', rate=False, time_unit=None, cell=0, ax=None):
    """Plot a per-step mass-balance budget directly from a Recorder ledger.

    Every term is plotted as its contribution to the chosen scope inventory
    (positive adds), so ``change == sum(contributions) + residual`` per step.
    Zero contribution terms are omitted; the change and residual lines are
    always drawn.

    Args:
        source (Recorder): Recorded streaming run.
        species (str): Physical ledger species name.
        scope (str): ``'sediment'``, ``'reservoir'``, or ``'combined'``.
        rate (bool): If True, plot step-mean rates; if False, cumulative amounts.
        time_unit (str | None): Optional target unit for time and step-mean rate.
        cell (int): Batch cell index in ``[0, N)`` (default 0). Must be 0 for a Column.
        ax (matplotlib.axes.Axes | None): Target Axes; creates a new figure when None.

    Returns:
        matplotlib.axes.Axes: The Axes drawn into.
    """
    ax, rate, name, t_unit, t_decl, rate_factor, is_batch, cell_idx = _validate_budget_inputs(
        source, species, scope, rate, time_unit, cell, ax,
    )
    if source.ledger('t0').size == 0:
        raise ValueError("budget() needs at least one recorded step")
    avail = list(source.ledger_species)
    if name not in avail:
        raise ValueError(f"Unknown species {name!r}. Available: {', '.join(avail) or 'none'}")
    _validate_budget_scope(source, name, scope)

    t0, t1, width, (change_lbl, change_vals), contribs, residual = _budget_terms(source, name, scope, cell_idx)
    x = _convert_time(np.concatenate(([t0[0]], t1)), t_decl, t_unit)
    converted = t_decl is not None

    ax = _ensure_ax(ax)
    _plot_step_or_cumulative(
        ax, x, change_vals, width,
        rate=rate, rate_factor=rate_factor, time_converted=converted,
        label=change_lbl, color='k', linewidth=2,
    )
    for lbl, vals in contribs:
        if np.any(vals != 0):
            _plot_step_or_cumulative(
                ax, x, vals, width,
                rate=rate, rate_factor=rate_factor, time_converted=converted, label=lbl,
            )
    _plot_step_or_cumulative(
        ax, x, residual, width,
        rate=rate, rate_factor=rate_factor, time_converted=converted,
        label='residual', linestyle=':', color='0.5',
    )

    ax.set_ylabel(_budget_ylabel(source, scope, rate, is_batch, t_unit))
    ax.set_xlabel(_fmt_label('Time', t_unit))
    ax.set_title(f'{name} budget ({scope})')
    ax.axhline(0.0, color='0.5', linewidth=0.8)
    ax.legend()
    return ax


def _recorder_step_rel_residual(source, name):
    inv0 = source.ledger('inventory_start', name)
    inv1 = source.ledger('inventory_end', name)
    top = source.ledger('top_flux', name)
    bot = source.ledger('bottom_flux', name)
    nl = source.ledger('nonlocal_', name)
    rxn = source.ledger('reaction_amounts', name)
    clp = source.ledger('clamp_amounts', name)
    hnr = source.ledger('henry_amounts', name)
    ab = source.ledger('acid_base_amounts', name)
    if inv0.ndim == 2:
        top, bot, nl = top[:, None], bot[:, None], nl[:, None]
    residual = (inv1 - inv0) + (top + bot) + nl - (rxn + clp + hnr + ab)
    throughput = (np.abs(top) + np.abs(bot) + np.abs(nl)
                  + np.abs(rxn) + np.abs(clp) + np.abs(hnr) + np.abs(ab))
    scale = np.maximum(np.maximum(np.abs(inv0), np.abs(inv1)), throughput)
    rel = np.zeros_like(scale, dtype=np.float64)
    nonzero = scale != 0
    rel[nonzero] = np.abs(residual[nonzero]) / scale[nonzero]
    return np.max(rel, axis=1) if rel.ndim == 2 else rel


def closure(source, species=None, *, ax=None, floor=1e-17):
    """Plot mass-balance relative closure residuals on a logarithmic scale.

    For a model or ``MassBalance``, draws one bar per species showing the run
    relative residual. For a ``Recorder``, draws per-step relative residuals
    over time.

    Args:
        source (Batch | Column | Recorder | MassBalance): Model, Recorder, or MassBalance.
        species (str | Iterable[str] | None): Optional species subset.
        ax (matplotlib.axes.Axes | None): Target Axes; creates a new figure when None.
        floor (float): Positive finite lower bound applied to plotted residuals
            so exact zeros remain visible on the log axis.

    Returns:
        matplotlib.axes.Axes: The Axes drawn into.
    """
    ax = _require_ax(ax)
    if (isinstance(floor, (bool, np.bool_))
            or not isinstance(floor, numbers.Real)
            or not math.isfinite(float(floor))
            or float(floor) <= 0.0):
        raise ValueError(f"floor must be a positive finite number, got {floor!r}")
    floor = float(floor)

    if _is_lab(source):
        parsed = _optional_selection(species, param='species')
        balance = source.mass_balance(parsed)
        names = _select_from(parsed, list(balance.species.keys()), param='species', unknown_label='species')
        ax = _draw_balance_closure(balance, names, floor, ax)
    elif isinstance(source, _diagnostics_mod.MassBalance):
        names = _select_from(species, list(source.species.keys()), param='species', unknown_label='species')
        ax = _draw_balance_closure(source, names, floor, ax)
    elif _is_recorder(source):
        t1 = source.ledger('t1')
        if t1.size == 0:
            raise ValueError("closure() needs at least one recorded step")
        names = _select_from(species, list(source.ledger_species), param='species', unknown_label='species')
        ax = _ensure_ax(ax)
        for name in names:
            rel = _recorder_step_rel_residual(source, name)
            ax.plot(t1, np.maximum(rel, floor), label=name)
        ax.set_ylabel('Relative residual per step')
        ax.set_xlabel(_fmt_label('Time', _plotutil._unit(source, 'time')))
        ax.set_title('Mass balance closure')
    else:
        raise TypeError(
            f"plot.closure() expects a Batch, Column, Recorder or MassBalance, got {type(source).__name__}"
        )

    ax.set_yscale('log')
    ax.axhline(1e-12, linestyle='--', color='0.5', label='rtol 1e-12')
    ax.legend()
    return ax


def _draw_balance_closure(balance, names, floor, ax):
    heights = [max(float(np.max(balance.species[name].relative_residual)), floor) for name in names]
    ax = _ensure_ax(ax)
    ax.bar(names, heights)
    ax.set_ylabel('Relative residual')
    ax.set_title(f'Mass balance closure ({balance.steps} steps)')
    return ax


def _history_pathways_data(source, reactions, rate, t_decl, t_unit, rate_factor):
    from porousmedialab import _monolithic

    available = list(source.estimated_rates)
    if not available:
        raise ValueError("The model has no rates to plot")
    names = _select_from(reactions, available, param='reactions', unknown_label='rate')

    if source.ode_method in _ADAPTIVE_METHODS and all(
        np.all(source.estimated_rates[name] == 0) for name in names
    ):
        warnings.warn(
            "Estimated rates are all zero. Adaptive solvers store rates only after model.reconstruct_rates()",
            UserWarning,
            stacklevel=3,
        )

    rate_names, weights = _monolithic.build_rate_weights(source)
    weight_map = dict(zip(rate_names, weights))
    volumes = np.asarray(source.control_volumes, dtype=np.float64)
    integrated = [(volumes * weight_map[name]) @ source.estimated_rates[name] for name in names]

    x = _convert_time(source.time, t_decl, t_unit)
    if rate:
        ys = [vals * rate_factor for vals in integrated] if t_decl is not None else integrated
    else:
        dt_arr = np.diff(source.time)
        ys = [
            np.concatenate(([0.0], np.cumsum(0.5 * (vals[1:] + vals[:-1]) * dt_arr)))
            for vals in integrated
        ]
    return names, x, ys


def _recorder_pathways_data(source, reactions, rate, t_decl, t_unit, rate_factor):
    t0 = source.ledger('t0')
    if t0.size == 0:
        raise ValueError("pathways() needs at least one recorded step")
    available = list(source.rate_names)
    if not available:
        if source.model is not None and not source.model.rates:
            raise ValueError("The model has no rates to plot")
        raise ValueError(
            "pathways() needs depth-integrated reaction amounts, which only coupling='monolithic' "
            "steps record (StepReport.rate_amounts is empty for operator-split streaming). "
            "Use coupling='monolithic', or run the Column with streaming=False and pass the model"
        )
    names = _select_from(reactions, available, param='reactions', unknown_label='rate')
    t1 = source.ledger('t1')
    width = source.ledger('dt')
    x = _convert_time(np.concatenate(([t0[0]], t1)), t_decl, t_unit)
    ys = []
    for name in names:
        amounts = source.ledger('rate_amounts', name)
        if rate:
            means = amounts / width
            if t_decl is not None:
                means = means * rate_factor
            ys.append(np.concatenate(([means[0]], means)))
        else:
            ys.append(np.concatenate(([0.0], np.cumsum(amounts))))
    return names, x, ys


def _check_nonnegative_stacked(names, ys):
    for name, y_vals in zip(names, ys):
        if np.any(y_vals < 0):
            raise ValueError(
                f"stacked=True needs non-negative values; rate {name!r} has negative values. "
                "Use stacked=False"
            )


def _draw_pathways(ax, x, names, ys, stacked, step_mode):
    if stacked:
        stack_kw = {'labels': names, 'step': 'pre'} if step_mode else {'labels': names}
        ax.stackplot(x, *ys, **stack_kw)
        return
    line_kw = {'drawstyle': 'steps-pre'} if step_mode else {}
    for name, y_vals in zip(names, ys):
        ax.plot(x, y_vals, label=name, **line_kw)


def pathways(source, reactions=None, *, rate=True, stacked=True, time_unit=None, ax=None):
    """Plot depth-integrated reaction rates or cumulative reaction amounts.

    For a history ``Column``, each rate is weighted by its carrier volume
    fraction ``w_r`` from ``_monolithic.build_rate_weights`` times
    ``control_volumes`` (dict-API rates without ``per`` use bulk weight 1.0),
    matching the monolithic ``rate_amounts`` ledger. For ``estimated_rates``,
    call ``reconstruct_rates()`` first to plot nodal rates at ``time[i]``;
    without reconstruction, ``rk4`` and ``butcher5`` store step-mean rates in
    column ``i - 1`` (leaving the last column at 0) and adaptive solvers hold
    zeros until ``reconstruct_rates()`` is called.

    Args:
        source (Column | Recorder): History Column or monolithic Column Recorder.
        reactions (str | Iterable[str] | None): Subset of rate names to plot.
        rate (bool): If True, plot depth-integrated rates; if False, cumulative amounts.
        stacked (bool): If True, draw a stacked area chart (requires non-negative values).
        time_unit (str | None): Optional target unit for time and rate.
        ax (matplotlib.axes.Axes | None): Target Axes; creates a new figure when None.

    Returns:
        matplotlib.axes.Axes: The Axes drawn into.
    """
    ax = _require_ax(ax)
    rate = _require_bool(rate, 'rate')
    stacked = _require_bool(stacked, 'stacked')
    _validate_source(source, 'pathways', allow_batch=False, allow_streaming=False)
    t_unit, t_decl, rate_factor = _time_spec(source, time_unit)

    is_rec = _is_recorder(source)
    if is_rec:
        names, x, ys = _recorder_pathways_data(source, reactions, rate, t_decl, t_unit, rate_factor)
    else:
        names, x, ys = _history_pathways_data(source, reactions, rate, t_decl, t_unit, rate_factor)

    if stacked:
        _check_nonnegative_stacked(names, ys)

    ax = _ensure_ax(ax)
    _draw_pathways(ax, x, names, ys, stacked, is_rec and rate)

    amt_unit = _amount_unit(source, is_batch=False)
    y_unit = _units_mod.per(amt_unit, t_unit) if rate else amt_unit
    y_base = 'Depth-integrated rate' if rate else 'Cumulative reaction amount'
    ax.set_ylabel(_fmt_label(y_base, y_unit))
    ax.set_xlabel(_fmt_label('Time', t_unit))
    ax.set_title('Reaction pathways')
    ax.legend()
    return ax


def _prepare_fit_axes(n, residuals, ncols, axes):
    if axes is not None:
        arr = np.asarray(axes, dtype=object)
        for item in arr.flat:
            if not isinstance(item, matplotlib.axes.Axes):
                raise TypeError(f"ax must be a matplotlib Axes or None, got {type(item).__name__}")
        if not residuals:
            if arr.size != n:
                raise ValueError(f"axes must hold {n} Axes, got {arr.size}")
            return arr.flat[0].figure, arr.reshape(n)
        if arr.size != 2 * n:
            raise ValueError(f"axes must hold {n} x 2 Axes (plot, residual) for residuals=True, got {arr.size}")
        return arr.flat[0].figure, arr.reshape(n, 2)

    c = min(ncols, n)
    r = math.ceil(n / c)
    if not residuals:
        fig, grid = plt.subplots(r, c, squeeze=False, figsize=(3.2 * c, 2.6 * r), constrained_layout=True)
        for extra in grid.flat[n:]:
            extra.remove()
        return fig, np.array(list(grid.flat[:n]), dtype=object)

    fig = plt.figure(figsize=(3.2 * c, 3.4 * r), constrained_layout=True)
    gs = fig.add_gridspec(2 * r, c, height_ratios=[3, 1] * r)
    out = np.empty((n, 2), dtype=object)
    for k in range(n):
        row, col = divmod(k, c)
        main = fig.add_subplot(gs[2 * row, col])
        resid = fig.add_subplot(gs[2 * row + 1, col], sharex=main)
        out[k, 0] = main
        out[k, 1] = resid
    return fig, out


def _fit_panel_title(lab, series_item):
    name = series_item.name
    if lab._export_axis()[0] == 'x':
        x_unit = _plotutil._unit(lab, 'length')
        return f'{name}, x = {float(lab.x[series_item.depth_index]):g}' + (f' {x_unit}' if x_unit else '')
    if lab.N > 1:
        return f'{name}, cell {series_item.depth_index}'
    return name


def _draw_fit_series(lab, series_item, measurement, main_ax, res_ax):
    name = series_item.name
    val_unit = _plotutil._concentration_unit(lab, name)
    t_unit = _plotutil._unit(lab, 'time')

    obs_vals = np.asarray(measurement['values'], dtype=float)
    obs_time = np.asarray(measurement['time'], dtype=float)
    finite = np.isfinite(obs_vals)
    has_sigma = 'sigma' in measurement and measurement['sigma'] is not None
    yerr = (
        np.broadcast_to(np.asarray(measurement['sigma'], dtype=float), obs_vals.shape)[finite]
        if has_sigma else None
    )

    main_ax.errorbar(obs_time[finite], obs_vals[finite], yerr=yerr, fmt='o', markersize=4, capsize=2, label='observed')
    main_ax.plot(lab.time, lab.species[name]['concentration'][series_item.depth_index], label='model')
    main_ax.set_title(_fit_panel_title(lab, series_item))
    main_ax.set_ylabel(_fmt_label(name, val_unit))
    main_ax.legend()

    if res_ax is None:
        main_ax.set_xlabel(_fmt_label('Time', t_unit))
        return

    sim = lab.species[name]['concentration'][series_item.depth_index, series_item.sim_idx]
    res_vec = (sim - series_item.observed) / series_item.sigma
    res_ax.plot(lab.time[series_item.sim_idx], res_vec, 'o', markersize=4)
    res_ax.axhline(0.0, color='0.5', linewidth=0.8)
    res_ylabel = '(model - observed) / sigma' if has_sigma else _fmt_label('model - observed', val_unit)
    res_ax.set_ylabel(res_ylabel)
    res_ax.set_xlabel(_fmt_label('Time', t_unit))


def _filter_fit_pairs(series, measurements, species):
    pairs = list(zip(series, measurements.values()))
    if species is None:
        return pairs
    measured = list(dict.fromkeys(item.name for item in series))
    selected = _parse_selection(species, param='species')
    measured_set = set(measured)
    for name in selected:
        if name not in measured_set:
            raise ValueError(f"No measurement for {name!r}. Measured: {', '.join(measured) or 'none'}")
    selected_set = set(selected)
    return [(item, meas) for item, meas in pairs if item.name in selected_set]


def fit(calibrator, *, species=None, residuals=True, ncols=2, axes=None):
    """Plot measured observations against the fitted model and optional residuals.

    Applies ``calibrator.res.x`` and solves ``calibrator.lab`` once so the
    plotted curves always match the fitted optimum (leaving ``calibrator.lab``
    at that state).

    Args:
        calibrator (Calibrator): Fitted ``Calibrator`` instance.
        species (str | Iterable[str] | None): Optional subset of measured species.
        residuals (bool): If True, draw a residual subplot below each series.
        ncols (int): Maximum number of panel columns when ``axes`` is None.
        axes (Sequence[matplotlib.axes.Axes] | None): Optional pre-allocated Axes
            of size ``n`` (``residuals=False``) or ``2 * n`` (``residuals=True``).

    Returns:
        tuple[matplotlib.figure.Figure, numpy.ndarray]: Figure and Axes array of
        shape ``(n,)`` or ``(n, 2)``.
    """
    from porousmedialab import calibrator as _calibrator_mod

    if not isinstance(calibrator, _calibrator_mod.Calibrator):
        raise TypeError(f"plot.fit() expects a Calibrator, got {type(calibrator).__name__}")
    residuals = _require_bool(residuals, 'residuals')
    ncols = _require_positive_int(ncols, 'ncols')

    x_opt = calibrator._require_fit('fit')
    calibrator._apply_parameters(x_opt)
    calibrator.lab.solve(verbose=False)

    pairs = _filter_fit_pairs(calibrator._series(), calibrator.measurements, species)
    fig, out_axes = _prepare_fit_axes(len(pairs), residuals, ncols, axes)
    for k, (item, meas) in enumerate(pairs):
        main_ax = out_axes[k, 0] if residuals else out_axes[k]
        res_ax = out_axes[k, 1] if residuals else None
        _draw_fit_series(calibrator.lab, item, meas, main_ax, res_ax)
    return fig, out_axes


def style(name='paper'):
    """Return a context manager that applies a PML plot style and restores rcParams on exit.

    Args:
        name (str): Style preset name, ``'paper'`` or ``'talk'``.

    Returns:
        contextlib.AbstractContextManager: Matplotlib ``rc_context`` manager.
    """
    if not isinstance(name, str) or name not in _STYLES:
        raise ValueError(f"Unknown style {name!r}. Available: paper, talk")
    return matplotlib.rc_context(dict(_STYLES[name]))
