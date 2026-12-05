import math
import numpy as np
import matplotlib.pyplot as plt
from porousmedialab.phcalc import Acid
import seaborn as sns
from matplotlib.colors import ListedColormap

from porousmedialab.units import per


def _label(base, unit, legacy):
    """Return 'base, unit' for a declared unit, else the label used before units existed."""
    return legacy if unit is None else f'{base}, {unit}'


def _unit(lab, key, factor=1):
    """Declared unit of an axis, or None when undeclared or rescaled by factor."""
    return (getattr(lab, 'units', None) or {}).get(key) if factor == 1 else None


def _concentration_unit(lab, element=None):
    elements = element if isinstance(element, (list, tuple)) else (element,)
    if any(name in ('Temperature', 'pH') for name in elements):
        return None
    return _unit(lab, 'concentration')


def _rate_unit(lab, element=None, factor=1):
    return per(_concentration_unit(lab, element), _unit(lab, 'time', factor))


def custom_plot(lab, x, y, ttl='', y_lbl='', x_lbl=''):
    plt.figure()
    ax = plt.subplot(111)
    plt.plot(x, y, lw=3)
    plt.title(ttl)
    plt.xlim(x[0], x[-1])
    plt.ylabel(y_lbl)
    plt.xlabel(x_lbl)
    ax.grid(linestyle='-', linewidth=0.2)
    return ax


def plot_batch_rates(batch, *args, **kwargs):
    for rate in sorted(batch.estimated_rates):
        plt.figure()
        plot_batch_rate(batch, rate, *args, **kwargs)


def plot_batch_rate(batch, rate, time_factor=1, idx=0):
    plt.plot(batch.time * time_factor,
             batch.estimated_rates[rate][idx] / time_factor, label=rate, lw=3)
    plt.ylabel(_label('Rate', _rate_unit(batch, factor=time_factor), r'Rate, $[\Delta C/\Delta T]$'))
    plt.xlabel(_label('Time', _unit(batch, 'time', time_factor), 'Time, [T]'))
    plt.legend(frameon=1)
    plt.grid(linestyle='-', linewidth=0.2)


def plot_batch_deltas(batch, *args, **kwargs):
    for element in sorted(batch.species):
        plt.figure()
        plot_batch_delta(batch, element, *args, **kwargs)


def _species_deltas(lab, element, selection=slice(None)):
    # Interval deltas use the timestamp at the end of each step.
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


def plot_batch_delta(batch, element, time_factor=1, idx=0):
    deltas = _species_deltas(batch, element)
    plt.plot(batch.time[1:] * time_factor, deltas[idx] / time_factor,
             label=element, lw=3)
    plt.ylabel(_label('Rate of change', _rate_unit(batch, element, time_factor),
                      r'Rate of change, $[\Delta C/ \Delta T]$'))
    plt.xlabel(_label('Time', _unit(batch, 'time', time_factor), 'Time, [T]'))
    plt.legend(frameon=1)
    plt.grid(linestyle='-', linewidth=0.2)


def saturation_index_countour(lab, elem1, elem2, Ks, labels=False):
    plt.figure()
    plt.title('Saturation index %s%s' % (elem1, elem2))
    resolution = 100
    n = math.ceil(lab.time.size / resolution)
    plt.xlabel(_label('Time', _unit(lab, 'time'), 'Time'))
    z = np.log10((lab.species[elem1]['concentration'][:, ::n] + 1e-8) * (
        lab.species[elem2]['concentration'][:, ::n] + 1e-8) / lab.constants[Ks])
    lim = np.max(abs(z))
    lim = np.linspace(-lim - 0.1, +lim + 0.1, 51)
    X, Y = np.meshgrid(lab.time[::n], -lab.x)
    CS = plt.contourf(X, Y, z, 20, cmap=ListedColormap(sns.color_palette(
        "RdBu_r", 101)), origin='lower', levels=lim, extend='both')
    if labels:
        plt.clabel(CS, inline=1, fontsize=10, colors='w')
    cbar = plt.colorbar(CS)
    plt.ylabel(_label('Depth', _unit(lab, 'length'), 'Depth'))
    ax = plt.gca()
    ax.ticklabel_format(useOffset=False)
    cbar.ax.set_ylabel('Saturation index %s%s' % (elem1, elem2))
    return ax


def plot_fractions(lab, idx=0):
    for component in lab.acid_base_components:
        if isinstance(component['pH_object'], Acid):
            plt.figure()
            for name in component.get('diagnostics', ()):
                plt.plot(lab.time, lab.diagnostics[name]['alpha'][idx], label=name)
            for name in component['species']:
                plt.plot(lab.time, lab.species[name]['alpha'][idx], label=name)
            plt.ylabel('Fraction')
            plt.xlabel(_label('Time', _unit(lab, 'time'), 'Time'))
            plt.legend(frameon=1)
            plt.grid(linestyle='-', linewidth=0.2)


def all_plot_depth_index(lab, *args, **kwargs):
    for element in sorted(lab.species):
        plt.figure()
        plot_depth_index(lab, element, *args, **kwargs, ax=None)


def plot_depth_index(lab, element, idx=0, time_to_plot=False, time_factor=1, ax=None):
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
        ax.plot(t, lab.species[element]['concentration']
                [idx][-num_of_elem:], lw=3, label=element)
        ax.set_title(element + ' concentration')
    elif isinstance(element, (list, tuple)):
        for e in element:
            ax.plot(t, lab.species[e]['concentration']
                    [idx][-num_of_elem:], lw=3, label=e)
    ax.legend(frameon=1)
    ax.grid(linestyle='-', linewidth=0.2)
    return ax


def _nearest_grid_index(grid, value, coordinate):
    lower, upper = grid[0], grid[-1]
    # Allow the rounding error in values such as 0.1 + 0.2 at the upper bound.
    lower_limit = math.nextafter(lower, -math.inf)
    upper_limit = math.nextafter(upper, math.inf)
    if not lower_limit <= value <= upper_limit:
        raise ValueError(f"{coordinate} {value} is outside [{lower}, {upper}]")
    return np.argmin(np.abs(grid - value))


def plot_depths(lab, element, depths=(0, 1, 2, 3, 4), time_to_plot=False):
    plt.figure()
    ax = plt.subplot(111)
    if element == 'Temperature':
        plt.title('Temperature at specific depths')
        plt.ylabel('Temperature, C')
    else:
        plt.title(element + ' concentration at specific depths')
        plt.ylabel(_label('Concentration', _concentration_unit(lab, element), 'Concentration'))
    if time_to_plot:
        num_of_elem = int(time_to_plot / lab.dt)
    else:
        num_of_elem = len(lab.time)
    t = lab.time[-num_of_elem:]
    plt.xlabel(_label('Time', _unit(lab, 'time'), 'Time'))
    for depth in depths:
        idx = _nearest_grid_index(lab.x, depth, 'Depth')
        plt.plot(t, lab.species[element]['concentration'][idx, -num_of_elem:],
                 lw=3, label=str(depth))
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5))
    ax.grid(linestyle='-', linewidth=0.2)
    return ax


def plot_times(lab, element, time_slices=(0, 1, 2, 3, 4)):
    plt.figure()
    ax = plt.subplot(111)
    if element == 'Temperature':
        plt.title('Temperature profile')
        plt.xlabel('Temperature, C')
    else:
        plt.title(element + ' concentration')
        plt.xlabel(_label('Concentration', _concentration_unit(lab, element), 'Concentration'))
    plt.ylabel(_label('Depth', _unit(lab, 'length'), 'Depth, cm'))
    for tms in time_slices:
        lbl = 'at time: %.2f ' % (tms)
        idx = _nearest_grid_index(lab.time, tms, 'Time')
        plt.plot(lab.species[element]['concentration'][:, idx],
                 -lab.x, lw=3, label=lbl)
    ax.legend(loc='center left', bbox_to_anchor=(1, 0.5), ncol=2)
    ax.grid(linestyle='-', linewidth=0.2)
    return ax


def plot_profiles(lab):
    for element in sorted(lab.species):
        plot_profile(lab, element)


def plot_profile(lab, element):
    plt.figure()
    plt.plot(lab.profiles[element], -lab.x,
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
    ax = plt.gca()
    ax.ticklabel_format(useOffset=False)
    ax.grid(linestyle='-', linewidth=0.2)
    plt.legend()
    plt.tight_layout()
    return ax


def plot_contourplots(lab, **kwargs):
    for element in sorted(lab.species):
        contour_plot(lab, element, **kwargs)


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


def contour_plot(lab, element, labels=False, days=False, last_year=False):
    selection = _contour_time_slice(lab.time, last_year)
    time = lab.time[selection]
    if days:
        time = time * 365
    X, Y = np.meshgrid(time, -lab.x)
    z = lab.species[element]['concentration'][:, selection]
    plt.figure()
    plt.title(element + ' concentration')
    plt.xlabel(_label('Time', _unit(lab, 'time', 365 if days else 1), 'Time'))
    CS = plt.contourf(X, Y, z, 51, cmap=ListedColormap(
        sns.color_palette("Blues", 51)), origin='lower')
    if labels:
        plt.clabel(CS, inline=1, fontsize=10, colors='w')
    cbar = plt.colorbar(CS)
    plt.ylabel(_label('Depth', _unit(lab, 'length'), 'Depth'))
    ax = plt.gca()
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
    rate = sorted(lab.estimated_rates)
    for r in rate:
        contour_plot_of_rates(lab, r, **kwargs)


def contour_plot_of_rates(lab, r, labels=False, last_year=False):
    selection = _contour_time_slice(lab.time, last_year)
    z = lab.estimated_rates[r][:, selection]
    X, Y = np.meshgrid(lab.time[selection], -lab.x)
    plt.figure()
    plt.title('{}'.format(r))
    plt.xlabel(_label('Time', _unit(lab, 'time'), 'Time'))
    CS = plt.contourf(X, Y, z, 20, cmap=ListedColormap(
        sns.color_palette("Blues", 51)))
    if labels:
        plt.clabel(CS, inline=1, fontsize=10, colors='w')
    cbar = plt.colorbar(CS)
    plt.ylabel(_label('Depth', _unit(lab, 'length'), 'Depth'))
    ax = plt.gca()
    ax.ticklabel_format(useOffset=False)
    cbar.ax.set_ylabel(_label('Rate %s' % r, _rate_unit(lab), 'Rate %s [M/V/T]' % r))
    return ax


def plot_contourplots_of_deltas(lab, **kwargs):
    elements = sorted(lab.species)
    if 'Temperature' in elements:
        elements.remove('Temperature')
    for element in elements:
        contour_plot_of_delta(lab, element, **kwargs)


def contour_plot_of_delta(lab, element, labels=False, last_year=False):
    time = lab.time[1:]
    selection = _contour_time_slice(time, last_year)
    z = _species_deltas(lab, element, selection)
    lim = np.max(np.abs(z))
    lim = np.linspace(-lim - 0.1, +lim + 0.1, 51)
    X, Y = np.meshgrid(time[selection], -lab.x)
    plt.figure()
    plt.title('Rate of %s consumption/production' % element)
    plt.xlabel(_label('Time', _unit(lab, 'time'), 'Time'))
    CS = plt.contourf(X, Y, z, 20, cmap=ListedColormap(sns.color_palette(
        "RdBu_r", 101)), origin='lower', levels=lim, extend='both')
    if labels:
        plt.clabel(CS, inline=1, fontsize=10, colors='w')
    cbar = plt.colorbar(CS)
    plt.ylabel(_label('Depth', _unit(lab, 'length'), 'Depth'))
    ax = plt.gca()
    ax.ticklabel_format(useOffset=False)
    cbar.ax.set_ylabel(_label('Rate of %s change' % element, _rate_unit(lab, element),
                              r'Rate of %s change $[\Delta/T]$' % element))
    return ax
