"""Legacy pyplot-based plotting helpers for Batch and Column models.

When an explicit ``ax`` is passed to a single-figure legacy helper, that
Axes is made current via ``plt.sca(ax)`` because legacy bodies draw through
the pyplot state machine. For pure Axes-level plotting without global pyplot
state, use :mod:`porousmedialab.plot`.
"""

import math
import numpy as np
import matplotlib.pyplot as plt
from porousmedialab.phcalc import Acid
import seaborn as sns
from matplotlib.colors import ListedColormap

from porousmedialab._plotutil import (  # noqa: F401
    _concentration_unit,
    _default_sample_indices,
    _label,
    _nearest_grid_index,
    _rate_unit,
    _unit,
)


_STREAMING_HINT = (
    ". Streaming models keep only the current profile: record the run with "
    "porousmedialab.Recorder and plot it with porousmedialab.plot"
)


def _require_history(lab, operation):
    if getattr(lab, 'streaming', False):
        raise RuntimeError(f"{operation}() requires streaming=False{_STREAMING_HINT}")


def _reject_ax(kwargs, function):
    if 'ax' in kwargs:
        raise TypeError(f"{function}() draws one figure per item and does not accept ax")


def _series(lab, name):
    """Stored (N, T) concentration of a species or an acid-base diagnostic."""
    if name in lab.species:
        return lab.species[name]['concentration']
    diagnostics = vars(lab).get('diagnostics', {})
    if name in diagnostics:
        return diagnostics[name]['concentration']
    raise KeyError(name)


def _profile(lab, name):
    """Current profile of a species, or the last stored column of a diagnostic."""
    if name in lab.profiles:
        return lab.profiles[name]
    return _series(lab, name)[:, -1]


def _target(ax):
    """Open a new figure when ax is None, else make ax current; return the Axes."""
    if ax is None:
        plt.figure()
        return plt.subplot(111)
    plt.sca(ax)
    return ax


def _default_legacy_samples(grid):
    lower = math.nextafter(grid[0], -math.inf)
    upper = math.nextafter(grid[-1], math.inf)
    legacy = (0, 1, 2, 3, 4)
    if all(lower <= value <= upper for value in legacy):
        return [(value, str(value)) for value in legacy]
    return [(grid[i], format(grid[i], '.4g')) for i in _default_sample_indices(grid.size)]


def custom_plot(lab, x, y, ttl='', y_lbl='', x_lbl='', *, ax=None):
    ax = _target(ax)
    plt.plot(x, y, lw=3)
    plt.title(ttl)
    plt.xlim(x[0], x[-1])
    plt.ylabel(y_lbl)
    plt.xlabel(x_lbl)
    ax.grid(linestyle='-', linewidth=0.2)
    return ax


def plot_batch_rates(batch, *args, **kwargs):
    _require_history(batch, 'plot_batch_rates')
    _reject_ax(kwargs, 'plot_batch_rates')
    axes = []
    for rate in sorted(batch.estimated_rates):
        plt.figure()
        axes.append(plot_batch_rate(batch, rate, *args, **kwargs))
    return axes


def plot_batch_rate(batch, rate, time_factor=1, idx=0, *, ax=None):
    _require_history(batch, 'plot_batch_rate')
    if ax is not None:
        plt.sca(ax)
    plt.plot(batch.time * time_factor,
             batch.estimated_rates[rate][idx] / time_factor, label=rate, lw=3)
    plt.ylabel(_label('Rate', _rate_unit(batch, factor=time_factor), r'Rate, $[\Delta C/\Delta T]$'))
    plt.xlabel(_label('Time', _unit(batch, 'time', time_factor), 'Time, [T]'))
    plt.legend(frameon=1)
    plt.grid(linestyle='-', linewidth=0.2)
    return plt.gca()


def plot_batch_deltas(batch, *args, **kwargs):
    _require_history(batch, 'plot_batch_deltas')
    _reject_ax(kwargs, 'plot_batch_deltas')
    axes = []
    for element in sorted(batch.species):
        plt.figure()
        axes.append(plot_batch_delta(batch, element, *args, **kwargs))
    return axes


def _species_deltas(lab, element, selection=slice(None)):
    # Interval deltas use the timestamp at the end of each step.
    if element not in lab.species:
        concentration = _series(lab, element)
        return ((concentration[:, 1:] - concentration[:, :-1]) / lab.dt)[:, selection]
    species = lab.species[element]
    rates = species['rates']
    width = rates.shape[1]
    size = lab.time.size
    if width == size - 1:
        return rates[:, selection]
    if width == size:
        concentration = species['concentration']
        end = concentration[:, 1:]
        start = concentration[:, :-1]
        return (end[:, selection] - start[:, selection]) / lab.dt
    raise ValueError(f"Rates for {element!r} have {width} columns. "
                     f"Expected {size - 1} or {size}.")


def plot_batch_delta(batch, element, time_factor=1, idx=0, *, ax=None):
    _require_history(batch, 'plot_batch_delta')
    deltas = _species_deltas(batch, element)
    if ax is not None:
        plt.sca(ax)
    plt.plot(batch.time[1:] * time_factor, deltas[idx] / time_factor,
             label=element, lw=3)
    plt.ylabel(_label('Rate of change', _rate_unit(batch, element, time_factor),
                      r'Rate of change, $[\Delta C/ \Delta T]$'))
    plt.xlabel(_label('Time', _unit(batch, 'time', time_factor), 'Time, [T]'))
    plt.legend(frameon=1)
    plt.grid(linestyle='-', linewidth=0.2)
    return plt.gca()


def saturation_index_countour(lab, elem1, elem2, Ks, labels=False, *, ax=None):
    _require_history(lab, 'saturation_index_contour')
    resolution = 100
    n = math.ceil(lab.time.size / resolution)
    z = np.log10((_series(lab, elem1)[:, ::n] + 1e-8) * (
        _series(lab, elem2)[:, ::n] + 1e-8) / lab.constants[Ks])
    lim = np.max(abs(z))
    lim = np.linspace(-lim - 0.1, +lim + 0.1, 51)
    X, Y = np.meshgrid(lab.time[::n], -lab.x)
    ax = _target(ax)
    plt.title('Saturation index %s%s' % (elem1, elem2))
    plt.xlabel(_label('Time', _unit(lab, 'time'), 'Time'))
    CS = plt.contourf(X, Y, z, 20, cmap=ListedColormap(sns.color_palette(
        "RdBu_r", 101)), origin='lower', levels=lim, extend='both')
    if labels:
        plt.clabel(CS, inline=1, fontsize=10, colors='w')
    cbar = plt.colorbar(CS)
    plt.ylabel(_label('Depth', _unit(lab, 'length'), 'Depth'))
    ax.ticklabel_format(useOffset=False)
    cbar.ax.set_ylabel('Saturation index %s%s' % (elem1, elem2))
    return ax


saturation_index_contour = saturation_index_countour


def _species_fraction(lab, component, name, idx, total):
    record = lab.species[name]
    if 'alpha' in record:
        return record['alpha'][idx]
    with np.errstate(divide='ignore', invalid='ignore'):
        return record['concentration'][idx] / total


def plot_fractions(lab, idx=0):
    """Plot acid-base speciation fractions over time at cell or node index ``idx``."""
    _require_history(lab, 'plot_fractions')
    axes = []
    for component in lab.acid_base_components:
        if not isinstance(component['pH_object'], Acid):
            continue
        plt.figure()
        for name in component.get('diagnostics', ()):
            plt.plot(lab.time, lab.diagnostics[name]['alpha'][idx], label=name)
        sp_names = component['species']
        total = None
        if sp_names and any('alpha' not in lab.species[name] for name in sp_names):
            total = sum(lab.species[name]['concentration'][idx] for name in sp_names)
        for name in sp_names:
            plt.plot(lab.time, _species_fraction(lab, component, name, idx, total), label=name)
        plt.ylabel('Fraction')
        plt.xlabel(_label('Time', _unit(lab, 'time'), 'Time'))
        plt.legend(frameon=1)
        plt.grid(linestyle='-', linewidth=0.2)
        axes.append(plt.gca())
    return axes


def all_plot_depth_index(lab, *args, **kwargs):
    _require_history(lab, 'all_plot_depth_index')
    _reject_ax(kwargs, 'all_plot_depth_index')
    axes = []
    for element in sorted(lab.species):
        plt.figure()
        axes.append(plot_depth_index(lab, element, *args, **kwargs, ax=None))
    return axes


def plot_depth_index(lab, element, idx=0, time_to_plot=False, time_factor=1, ax=None):
    _require_history(lab, 'plot_depth_index')
    if ax is None:
        ax = plt.subplot(111)
    if element == 'Temperature':
        ax.set_title('Temperature')
        ax.set_ylabel('Temperature, C')
    elif element == 'pH':
        ax.set_title('pH')
        ax.set_ylabel('pH')
    else:
        ax.set_ylabel(_label('Concentration', _concentration_unit(lab, element), 'Concentration'))
    if time_to_plot:
        num_of_elem = int(time_to_plot / lab.dt)
    else:
        num_of_elem = len(lab.time)
    t = lab.time[-num_of_elem:] * time_factor
    ax.set_xlabel(_label('Time', _unit(lab, 'time', time_factor), 'Time'))
    if isinstance(element, str):
        ax.plot(t, _series(lab, element)[idx][-num_of_elem:], lw=3, label=element)
        if element not in ('Temperature', 'pH'):
            ax.set_title(element + ' concentration')
    elif isinstance(element, (list, tuple)):
        for e in element:
            ax.plot(t, _series(lab, e)[idx][-num_of_elem:], lw=3, label=e)
    ax.legend(frameon=1)
    ax.grid(linestyle='-', linewidth=0.2)
    return ax


def plot_depths(lab, element, depths=None, time_to_plot=False, *, ax=None):
    _require_history(lab, 'plot_depths')
    conc = _series(lab, element)
    if depths is None:
        samples = _default_legacy_samples(lab.x)
    else:
        samples = [(depth, str(depth)) for depth in depths]
    indexed = [(_nearest_grid_index(lab.x, depth, 'Depth'), lbl) for depth, lbl in samples]
    if time_to_plot:
        num_of_elem = int(time_to_plot / lab.dt)
    else:
        num_of_elem = len(lab.time)
    t = lab.time[-num_of_elem:]
    ax = _target(ax)
    if element == 'Temperature':
        plt.title('Temperature at specific depths')
        plt.ylabel('Temperature, C')
    else:
        plt.title(element + ' concentration at specific depths')
        plt.ylabel(_label('Concentration', _concentration_unit(lab, element), 'Concentration'))
    plt.xlabel(_label('Time', _unit(lab, 'time'), 'Time'))
    for idx, lbl in indexed:
        plt.plot(t, conc[idx, -num_of_elem:], lw=3, label=lbl)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    ax.grid(linestyle='-', linewidth=0.2)
    return ax


def plot_times(lab, element, time_slices=None, *, ax=None):
    _require_history(lab, 'plot_times')
    conc = _series(lab, element)
    if time_slices is None:
        slices = [value for value, _ in _default_legacy_samples(lab.time)]
    else:
        slices = list(time_slices)
    indexed = [(_nearest_grid_index(lab.time, tms, 'Time'), tms) for tms in slices]
    ax = _target(ax)
    if element == 'Temperature':
        plt.title('Temperature profile')
        plt.xlabel('Temperature, C')
    else:
        plt.title(element + ' concentration')
        plt.xlabel(_label('Concentration', _concentration_unit(lab, element), 'Concentration'))
    plt.ylabel(_label('Depth', _unit(lab, 'length'), 'Depth, cm'))
    for idx, tms in indexed:
        lbl = 'at time: %.2f ' % (tms)
        plt.plot(conc[:, idx], -lab.x, lw=3, label=lbl)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), ncol=2)
    ax.grid(linestyle='-', linewidth=0.2)
    return ax


def plot_profiles(lab):
    return [plot_profile(lab, element) for element in sorted(lab.species)]


def plot_profile(lab, element, *, ax=None):
    profile = _profile(lab, element)
    created = ax is None
    ax = _target(ax)
    plt.plot(profile, -lab.x,
             sns.xkcd_rgb["denim blue"], lw=3, label=element)
    if element == 'Temperature':
        plt.title('Temperature profile')
        plt.xlabel('Temperature, C')
    elif element == 'pH':
        plt.title('pH profile')
        plt.xlabel('pH')
    else:
        plt.title('%s concentration' % (element, ))
        plt.xlabel(_label('Concentration', _concentration_unit(lab, element), 'Concentration'))
    plt.ylabel(_label('Depth', _unit(lab, 'length'), 'Depth'))
    ax.ticklabel_format(useOffset=False)
    ax.grid(linestyle='-', linewidth=0.2)
    plt.legend()
    if created:
        plt.tight_layout()
    return ax


def plot_contourplots(lab, **kwargs):
    _require_history(lab, 'plot_contourplots')
    _reject_ax(kwargs, 'plot_contourplots')
    return [contour_plot(lab, element, **kwargs) for element in sorted(lab.species)]


def _contour_time_slice(time, last_year):
    start = 0
    if last_year and time.size:
        end = time[-1]
        # Keep a sample on the cutoff despite rounding in the subtraction.
        cutoff = end - 1 - math.ulp(max(1.0, abs(end)))
        start = np.searchsorted(time, cutoff)
    count = time.size - start
    if count < 2:
        raise ValueError("Contour plots require at least two samples in the time window")
    return slice(start, None, math.ceil(count / 100))


def contour_plot(lab, element, labels=False, days=False, last_year=False, *, ax=None):
    _require_history(lab, 'contour_plot')
    selection = _contour_time_slice(lab.time, last_year)
    time = lab.time[selection]
    if days:
        time = time * 365
    X, Y = np.meshgrid(time, -lab.x)
    z = _series(lab, element)[:, selection]
    ax = _target(ax)
    plt.title(element + ' concentration')
    plt.xlabel(_label('Time', _unit(lab, 'time', 365 if days else 1), 'Time'))
    CS = plt.contourf(X, Y, z, 51, cmap=ListedColormap(
        sns.color_palette("Blues", 51)), origin='lower')
    if labels:
        plt.clabel(CS, inline=1, fontsize=10, colors='w')
    cbar = plt.colorbar(CS)
    plt.ylabel(_label('Depth', _unit(lab, 'length'), 'Depth'))
    ax.ticklabel_format(useOffset=False)
    cbar.ax.set_ylabel(_label(element, _concentration_unit(lab, element), '%s [M/V]' % element))
    if element == 'Temperature':
        plt.title('Temperature contour plot')
        cbar.ax.set_ylabel('Temperature, C')
    if element == 'pH':
        plt.title('pH contour plot')
        cbar.ax.set_ylabel('pH')
    return ax


def plot_contourplots_of_rates(lab, **kwargs):
    _require_history(lab, 'plot_contourplots_of_rates')
    _reject_ax(kwargs, 'plot_contourplots_of_rates')
    return [contour_plot_of_rates(lab, r, **kwargs) for r in sorted(lab.estimated_rates)]


def contour_plot_of_rates(lab, r, labels=False, last_year=False, *, ax=None):
    _require_history(lab, 'contour_plot_of_rates')
    selection = _contour_time_slice(lab.time, last_year)
    z = lab.estimated_rates[r][:, selection]
    X, Y = np.meshgrid(lab.time[selection], -lab.x)
    ax = _target(ax)
    plt.title('{}'.format(r))
    plt.xlabel(_label('Time', _unit(lab, 'time'), 'Time'))
    CS = plt.contourf(X, Y, z, 20, cmap=ListedColormap(
        sns.color_palette("Blues", 51)))
    if labels:
        plt.clabel(CS, inline=1, fontsize=10, colors='w')
    cbar = plt.colorbar(CS)
    plt.ylabel(_label('Depth', _unit(lab, 'length'), 'Depth'))
    ax.ticklabel_format(useOffset=False)
    cbar.ax.set_ylabel(_label('Rate %s' % r, _rate_unit(lab), 'Rate %s [M/V/T]' % r))
    return ax


def plot_contourplots_of_deltas(lab, **kwargs):
    _require_history(lab, 'plot_contourplots_of_deltas')
    _reject_ax(kwargs, 'plot_contourplots_of_deltas')
    elements = sorted(lab.species)
    if 'Temperature' in elements:
        elements.remove('Temperature')
    return [contour_plot_of_delta(lab, element, **kwargs) for element in elements]


def contour_plot_of_delta(lab, element, labels=False, last_year=False, *, ax=None):
    _require_history(lab, 'contour_plot_of_delta')
    time = lab.time[1:]
    selection = _contour_time_slice(time, last_year)
    z = _species_deltas(lab, element, selection)
    peak = float(np.max(np.abs(z)))
    if peak == 0.0:
        peak = 1e-30
    lim = np.linspace(-peak, peak, 51)
    X, Y = np.meshgrid(time[selection], -lab.x)
    ax = _target(ax)
    plt.title('Rate of %s consumption/production' % element)
    plt.xlabel(_label('Time', _unit(lab, 'time'), 'Time'))
    CS = plt.contourf(X, Y, z, 20, cmap=ListedColormap(sns.color_palette(
        "RdBu_r", 101)), origin='lower', levels=lim, extend='both')
    if labels:
        plt.clabel(CS, inline=1, fontsize=10, colors='w')
    cbar = plt.colorbar(CS)
    plt.ylabel(_label('Depth', _unit(lab, 'length'), 'Depth'))
    ax.ticklabel_format(useOffset=False)
    cbar.ax.set_ylabel(_label('Rate of %s change' % element, _rate_unit(lab, element),
                              r'Rate of %s change $[\Delta/T]$' % element))
    return ax
