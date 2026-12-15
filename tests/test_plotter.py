"""Smoke and regression tests for plotting functions."""

import os
from pathlib import Path
import subprocess
import sys

import pytest
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend for testing
import matplotlib.pyplot as plt

from porousmedialab.batch import Batch
from porousmedialab.column import Column


class TestBatchPlotSmoke:
    """Smoke tests for Batch plotting methods."""

    @pytest.fixture
    def solved_batch(self):
        """Create a solved batch for plotting tests."""
        batch = Batch(tend=1.0, dt=0.01)
        batch.add_species('A', init_conc=1.0)
        batch.add_species('B', init_conc=0.0)
        batch.constants['k'] = 1.0
        batch.rates['R'] = 'k * A'
        batch.dcdt['A'] = '-R'
        batch.dcdt['B'] = 'R'
        batch.solve(verbose=False)
        batch.reconstruct_rates()
        return batch

    def test_single_species_plot_has_legend_label(self, solved_batch):
        """A single species plot has a labeled legend entry."""
        try:
            ax = solved_batch.plot('A')
            assert [text.get_text() for text in ax.get_legend().get_texts()] == ['A']
        finally:
            plt.close('all')

    def test_plot_profiles_runs(self, solved_batch):
        """plot_profiles should execute without error."""
        try:
            solved_batch.plot_profiles()
        finally:
            plt.close('all')

    def test_plot_rates_scales_time_and_rate(self, solved_batch):
        try:
            solved_batch.plot_rates(time_factor=2)
            (line,) = plt.gca().lines
            np.testing.assert_allclose(line.get_xdata(), solved_batch.time * 2)
            np.testing.assert_allclose(
                line.get_ydata(), solved_batch.species['A']['concentration'][0] / 2,
            )
            assert line.get_label() == 'R'
        finally:
            plt.close('all')


class TestColumnPlotSmoke:
    """Smoke tests for Column plotting methods."""

    @pytest.fixture
    def solved_column(self):
        """Create a solved column for plotting tests."""
        col = Column(length=10, dx=0.5, tend=0.5, dt=0.01, w=0)
        col.add_species(
            theta=1, name='C', D=1.0, init_conc=0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='dirichlet'
        )
        col.solve(verbose=False)
        return col

    def test_plot_profile_runs(self, solved_column):
        """plot_profile should execute without error."""
        try:
            ax = solved_column.plot_profile('C')
            assert ax is not None
        finally:
            plt.close('all')

    def test_plot_profiles_runs(self, solved_column):
        """plot_profiles should execute without error."""
        try:
            solved_column.plot_profiles()
        finally:
            plt.close('all')

    def test_contour_plot_runs(self, solved_column):
        """contour_plot should execute without error."""
        try:
            ax = solved_column.contour_plot('C')
            assert ax is not None
        finally:
            plt.close('all')

    def test_plot_depths_runs(self, solved_column):
        """plot_depths should execute without error."""
        try:
            ax = solved_column.plot_depths('C', depths=[0, 2, 4])
            assert ax is not None
        finally:
            plt.close('all')

    def test_plot_times_runs(self, solved_column):
        """plot_times should execute without error."""
        try:
            ax = solved_column.plot_times('C', time_slices=[0.1, 0.3, 0.5])
            assert ax is not None
        finally:
            plt.close('all')

    @pytest.fixture
    def solved_column_with_rates(self):
        """Create a solved column with reactions for rate plotting tests."""
        col = Column(length=10, dx=0.5, tend=0.5, dt=0.01, w=0)
        col.add_species(
            theta=1, name='A', D=1.0, init_conc=1.0,
            bc_top_value=1, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='dirichlet'
        )
        col.add_species(
            theta=1, name='B', D=0.5, init_conc=0.0,
            bc_top_value=0, bc_top_type='dirichlet',
            bc_bot_value=0, bc_bot_type='dirichlet'
        )
        col.constants['k'] = 1.0
        col.rates['R'] = 'k * A'
        col.dcdt['A'] = '-R'
        col.dcdt['B'] = 'R'
        col.solve(verbose=False)
        return col

    @pytest.mark.parametrize('last_year', [False, True])
    def test_contour_plot_of_rates_aligns_field(
        self, solved_column_with_rates, contour_data, last_year,
    ):
        column = solved_column_with_rates
        column.reconstruct_rates()
        try:
            column.contour_plot_of_rates('R', last_year=last_year)
            (time, field), = contour_data
            np.testing.assert_allclose(time, column.time)
            np.testing.assert_allclose(field, column.estimated_rates['R'])
        finally:
            plt.close('all')

    @pytest.mark.parametrize(
        'last_year, reconstructed', [(False, True), (True, True), (True, False)],
    )
    def test_contour_plot_of_delta_aligns_intervals(
        self, solved_column_with_rates, contour_data, last_year, reconstructed,
    ):
        column = solved_column_with_rates
        if reconstructed:
            column.reconstruct_rates()
        concentration = column.species['A']['concentration']
        try:
            column.contour_plot_of_delta('A', last_year=last_year)
            (time, field), = contour_data
            np.testing.assert_allclose(time, column.time[1:])
            np.testing.assert_allclose(field, np.diff(concentration, axis=1) / column.dt)
        finally:
            plt.close('all')

    def test_saturation_index_draws_depth_and_colorbar(self, solved_column_with_rates):
        column = solved_column_with_rates
        column.constants['Ks'] = 0.1
        try:
            ax = column.plot_saturation_index('A', 'B', 'Ks')
            np.testing.assert_allclose(ax.get_xlim(), [0, 0.5])
            np.testing.assert_allclose(ax.get_ylim(), [-10, 0])
            assert ax.figure.axes[-1].get_ylabel() == 'Saturation index AB'
        finally:
            plt.close('all')


class TestCustomPlotSmoke:
    """Smoke tests for custom plot function."""

    def test_custom_plot_runs(self):
        """custom_plot should execute without error."""
        from porousmedialab.plotter import custom_plot

        col = Column(length=10, dx=1, tend=1.0, dt=0.01)
        x = np.linspace(0, 10, 100)
        y = np.sin(x)

        try:
            ax = custom_plot(col, x, y, ttl='Test', y_lbl='Y', x_lbl='X')
            assert ax is not None
        finally:
            plt.close('all')


class TestFigureCleanup:
    """Tests that figures are properly created."""

    def test_figures_created(self):
        """Verify that plotting creates figure objects."""
        from porousmedialab.plotter import custom_plot

        col = Column(length=10, dx=1, tend=1.0, dt=0.01)
        x = np.array([1, 2, 3])
        y = np.array([1, 4, 9])

        try:
            # Record figure count before
            n_before = len(plt.get_fignums())

            custom_plot(col, x, y)

            # Should have created at least one figure
            n_after = len(plt.get_fignums())
            assert n_after > n_before
        finally:
            plt.close('all')


@pytest.fixture
def contour_data(monkeypatch):
    """Record the time and field passed to the real contour renderer."""
    drawn = []
    contourf = plt.contourf

    def record(x, y, field, *args, **kwargs):
        drawn.append((x[0], field))
        return contourf(x, y, field, *args, **kwargs)

    monkeypatch.setattr(plt, 'contourf', record)
    return drawn


def _column_with_values(element, tend, dt):
    column = Column(length=0.3, dx=0.1, tend=tend, dt=dt)
    column.add_species(
        theta=1, name=element, D=0, init_conc=0,
        bc_top_value=0, bc_top_type='dirichlet',
        bc_bot_value=0, bc_bot_type='dirichlet', int_transport=False,
    )
    values = column.species[element]['concentration']
    values[:] = np.arange(values.size).reshape(values.shape)
    return column, values


@pytest.mark.parametrize('ode_method', ['scipy', 'rk4'])
def test_batch_deltas_report_total_change_before_and_after_reconstruction(ode_method):
    batch = Batch(tend=0.3, dt=0.1, ode_method=ode_method)
    batch.add_species('A', init_conc=0.15)
    batch.rates['R'] = '1.0'
    batch.dcdt['A'] = '-R'
    batch.solve(verbose=False)
    species = batch.species['A']
    stored_rates = species['rates'].copy()
    expected_change = np.diff(species['concentration'][0]) / batch.dt

    try:
        batch.plot_deltas(time_factor=2)
        drawn = {line.get_label(): line for number in plt.get_fignums()
                 for line in plt.figure(number).axes[0].lines}
        assert drawn.keys() == batch.species.keys()
        np.testing.assert_allclose(drawn['A'].get_xdata(), batch.time[1:] * 2)
        np.testing.assert_allclose(drawn['A'].get_ydata(), expected_change / 2)
        np.testing.assert_array_equal(species['rates'], stored_rates)

        batch.reconstruct_rates()
        plt.figure()
        batch.plot_delta('A', time_factor=2)
        (line,) = plt.gca().lines
        np.testing.assert_allclose(line.get_xdata(), drawn['A'].get_xdata())
        np.testing.assert_allclose(line.get_ydata(), drawn['A'].get_ydata())
    finally:
        plt.close('all')


def test_batch_fractions_plot_acid_species_over_time():
    batch = Batch(tend=0.3, dt=0.1)
    for name, initial in [('HAc', 0.01), ('Ac', 0.0), ('Na', 0.0)]:
        batch.add_species(name, init_conc=initial)
    batch.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
    batch.add_ion('Na', charge=1)
    batch.solve(verbose=False)

    try:
        batch.plot_fractions()
        (number,) = plt.get_fignums()
        lines = plt.figure(number).axes[0].lines
        assert [line.get_label() for line in lines] == ['HAc', 'Ac']
        for line in lines:
            np.testing.assert_allclose(line.get_xdata(), batch.time)
        np.testing.assert_allclose(sum(line.get_ydata() for line in lines), 1)
    finally:
        plt.close('all')


@pytest.mark.parametrize(
    'element, tend, last_year, days, selection, colorbar_label',
    [
        ('C', 0.5, False, True, slice(None), 'C [M/V]'),
        ('Temperature', 0.5, True, False, slice(None), 'Temperature, C'),
        ('pH', 1.1, True, False, slice(10, None, 2), 'pH'),
    ],
    ids=['days', 'short-temperature', 'downsampled-ph'],
)
def test_contour_plot_pairs_time_and_field(
    contour_data, element, tend, last_year, days, selection, colorbar_label,
):
    column, values = _column_with_values(element, tend, dt=0.01)
    try:
        ax = column.contour_plot(element, last_year=last_year, days=days)
        (time, field), = contour_data
        np.testing.assert_allclose(time, column.time[selection] * (365 if days else 1))
        np.testing.assert_allclose(field, values[:, selection])
        assert ax.figure.axes[-1].get_ylabel() == colorbar_label
    finally:
        plt.close('all')


def test_last_year_contour_reports_insufficient_samples():
    column, _ = _column_with_values('C', tend=4, dt=2)
    try:
        with pytest.raises(ValueError, match='at least two samples'):
            column.contour_plot('C', last_year=True)
    finally:
        plt.close('all')


@pytest.mark.parametrize('coordinate', ['Depth', 'Time'])
def test_plot_coordinates_choose_nearest_grid_node(coordinate):
    column, values = _column_with_values('C', tend=0.3, dt=0.1)
    positions = [0.3, 0.28, 0.1 + 0.2]
    try:
        if coordinate == 'Depth':
            ax = column.plot_depths('C', depths=positions)
            expected = values[3, :]
            drawn = [line.get_ydata() for line in ax.lines]
        else:
            ax = column.plot_times('C', time_slices=positions)
            expected = values[:, 3]
            drawn = [line.get_xdata() for line in ax.lines]
        assert len(drawn) == len(positions)
        for data in drawn:
            np.testing.assert_allclose(data, expected)
    finally:
        plt.close('all')


def test_plot_coordinates_reject_values_outside_grid():
    column, _ = _column_with_values('C', tend=0.3, dt=0.1)
    try:
        with pytest.raises(ValueError, match='Depth'):
            column.plot_depths('C', depths=[-0.01])
        with pytest.raises(ValueError, match='Time'):
            column.plot_times('C', time_slices=[0.31])
    finally:
        plt.close('all')


def test_plotting_imports_preserve_matplotlib_style():
    check_style = """
import copy
import importlib

import matplotlib
import matplotlib.pyplot

before = copy.deepcopy(dict(matplotlib.rcParams))
for module in ('porousmedialab', 'porousmedialab.batch', 'porousmedialab.column'):
    importlib.import_module(module)
    after = dict(matplotlib.rcParams)
    assert after == before, (module, sorted(key for key in before if before[key] != after[key]))
"""
    subprocess.run(
        [sys.executable, '-c', check_style],
        check=True,
        cwd=Path(__file__).resolve().parents[1],
        env={**os.environ, 'MPLBACKEND': 'Agg'},
    )


# Each changed axis has a literal expected label for the four declarations below.
# Unchanged axes use their literal labels directly in the case table.
_PLOT_UNITS = (None, {'length': 'cm', 'time': 'yr', 'concentration': 'mmol/L'},
               {'time': 'd'}, {'length': 'm', 'concentration': 'umol/g'})
_PLOT_LABELS = {
    'time': ('Time', 'Time, yr', 'Time, d', 'Time'),
    'rate_time': ('Time, [T]', 'Time, yr', 'Time, d', 'Time, [T]'),
    'concentration': ('Concentration', 'Concentration, mmol/L',
                      'Concentration', 'Concentration, umol/g'),
    'depth': ('Depth', 'Depth, cm', 'Depth', 'Depth, m'),
    'time_slice_depth': ('Depth, cm', 'Depth, cm', 'Depth, cm', 'Depth, m'),
    'rate': (r'Rate, $[\Delta C/\Delta T]$', 'Rate, mmol/L/yr',
             r'Rate, $[\Delta C/\Delta T]$', r'Rate, $[\Delta C/\Delta T]$'),
    'delta': (r'Rate of change, $[\Delta C/ \Delta T]$', 'Rate of change, mmol/L/yr',
              r'Rate of change, $[\Delta C/ \Delta T]$', r'Rate of change, $[\Delta C/ \Delta T]$'),
    'rate_colorbar': ('Rate R [M/V/T]', 'Rate R, mmol/L/yr', 'Rate R [M/V/T]', 'Rate R [M/V/T]'),
}
_PLOT_SPECIES = ('A', 'Ac', 'B', 'HAc', 'Na')
for _species in _PLOT_SPECIES:
    _PLOT_LABELS[f'contour_{_species}'] = (f'{_species} [M/V]', f'{_species}, mmol/L',
                                         f'{_species} [M/V]', f'{_species}, umol/g')
    _legacy_delta = rf'Rate of {_species} change $[\Delta/T]$'
    _PLOT_LABELS[f'delta_{_species}'] = (_legacy_delta, f'Rate of {_species} change, mmol/L/yr',
                                        _legacy_delta, _legacy_delta)


@pytest.fixture(scope='module', params=range(len(_PLOT_UNITS)), ids=['unset', 'full', 'time', 'length-conc'])
def unit_label_models(request):
    declared = _PLOT_UNITS[request.param]
    batch_units = {key: value for key, value in (declared or {}).items() if key != 'length'}
    batch = Batch(.3, .01, units=batch_units or None)
    column = Column(1, .1, .3, .01, units=declared)
    for name in ('A', 'B', 'HAc', 'Ac', 'Na', 'Temperature'):
        initial = {'A': 1., 'HAc': .01, 'Temperature': 5.}.get(name, 0.)
        top = {'A': 2., 'Temperature': 10.}.get(name, initial)
        batch.add_species(name, init_conc=initial)
        column.add_species(.9, name, 1., initial, top, 'dirichlet', 0., 'flux')
    for model in (batch, column):
        model.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
        model.add_ion('Na', charge=1)
        model.rates['R'] = 'A'
        model.dcdt.update(A='-R', B='R')
        model.solve(verbose=False)
        model.reconstruct_rates()
    column.constants['Ks'] = .1
    return request.param, {'batch': batch, 'column': column}


@pytest.mark.parametrize('kind, method, args, kwargs, expected_axes', [
    ('batch', 'plot', ('A',), {}, [('time', 'concentration')]),
    ('batch', 'plot', (['A', 'B'],), {}, [('time', 'concentration')]),
    ('batch', 'plot', (['A', 'Temperature', 'pH'],), {}, [('time', 'Concentration')]),
    ('batch', 'plot', ('Temperature',), {}, [('time', 'Temperature, C')]),
    ('batch', 'plot', ('pH',), {}, [('time', 'pH')]),
    ('batch', 'plot', ('A',), {'time_factor': 2}, [('Time', 'concentration')]),
    ('batch', 'plot_profiles', (), {},
     [('time', 'concentration')] * 5 + [('time', 'Temperature, C'), ('time', 'pH')]),
    ('batch', 'plot_fractions', (), {}, [('time', 'Fraction')]),
    ('batch', 'plot_rates', (), {}, [('rate_time', 'rate')]),
    ('batch', 'plot_rate', ('R',), {}, [('rate_time', 'rate')]),
    ('batch', 'plot_rate', ('R',), {'time_factor': 2}, [('Time, [T]', r'Rate, $[\Delta C/\Delta T]$')]),
    ('batch', 'plot_deltas', (), {}, [('rate_time', 'delta')] * 5
     + [('rate_time', r'Rate of change, $[\Delta C/ \Delta T]$')] * 2),
    ('batch', 'plot_delta', ('A',), {}, [('rate_time', 'delta')]),
    ('batch', 'plot_delta', ('A',), {'time_factor': 2},
     [('Time, [T]', r'Rate of change, $[\Delta C/ \Delta T]$')]),
    ('column', 'plot_profile', ('A',), {}, [('concentration', 'depth')]),
    ('column', 'plot_profile', ('Temperature',), {}, [('Temperature, C', 'depth')]),
    ('column', 'plot_profile', ('pH',), {}, [('pH', 'depth')]),
    ('column', 'plot_profiles', (), {},
     [('concentration', 'depth')] * 5 + [('Temperature, C', 'depth'), ('pH', 'depth')]),
    ('column', 'plot_depths', ('A', (0., .5)), {}, [('time', 'concentration')]),
    ('column', 'plot_depths', ('Temperature', (0., .5)), {}, [('time', 'Temperature, C')]),
    ('column', 'plot_depths', ('pH', (0., .5)), {}, [('time', 'Concentration')]),
    ('column', 'plot_times', ('A', (0., .1)), {}, [('concentration', 'time_slice_depth')]),
    ('column', 'plot_times', ('Temperature', (0., .1)), {}, [('Temperature, C', 'time_slice_depth')]),
    ('column', 'plot_times', ('pH', (0., .1)), {}, [('Concentration', 'time_slice_depth')]),
    ('column', 'contour_plot', ('A',), {}, [('time', 'depth'), ('', 'contour_A')]),
    ('column', 'contour_plot', ('A',), {'days': True}, [('Time', 'depth'), ('', 'contour_A')]),
    ('column', 'contour_plot', ('Temperature',), {}, [('time', 'depth'), ('', 'Temperature, C')]),
    ('column', 'contour_plot', ('pH',), {}, [('time', 'depth'), ('', 'pH')]),
    ('column', 'plot_contourplots', (), {},
     [axis for name in _PLOT_SPECIES for axis in (('time', 'depth'), ('', f'contour_{name}'))]
     + [('time', 'depth'), ('', 'Temperature, C'), ('time', 'depth'), ('', 'pH')]),
    ('column', 'contour_plot_of_rates', ('R',), {}, [('time', 'depth'), ('', 'rate_colorbar')]),
    ('column', 'plot_contourplots_of_rates', (), {}, [('time', 'depth'), ('', 'rate_colorbar')]),
    ('column', 'contour_plot_of_delta', ('A',), {}, [('time', 'depth'), ('', 'delta_A')]),
    ('column', 'contour_plot_of_delta', ('pH',), {},
     [('time', 'depth'), ('', r'Rate of pH change $[\Delta/T]$')]),
    ('column', 'plot_contourplots_of_deltas', (), {},
     [axis for name in _PLOT_SPECIES for axis in (('time', 'depth'), ('', f'delta_{name}'))]
     + [('time', 'depth'), ('', r'Rate of pH change $[\Delta/T]$')]),
    ('column', 'plot_saturation_index', ('A', 'B', 'Ks'), {}, [('time', 'depth'), ('', 'Saturation index AB')]),
    ('column', 'custom_plot', ([0, 1], [1, 0], 'T', 'Y', 'X'), {}, [('X', 'Y')]),
])
def test_plot_axis_labels_follow_unit_declaration(unit_label_models, kind, method, args, kwargs, expected_axes):
    declaration, models = unit_label_models
    expected = [tuple(_PLOT_LABELS.get(label, (label,) * 4)[declaration] for label in pair)
                for pair in expected_axes]
    try:
        getattr(models[kind], method)(*args, **kwargs)
        actual = [(ax.get_xlabel(), ax.get_ylabel())
                  for number in plt.get_fignums() for ax in plt.figure(number).axes]
        assert actual == expected
    finally:
        plt.close('all')


# --- Issue #167 legacy plotter contract tests (L1-L8) ---


def _carbonate_column(*, streaming=False):
    col = Column(1.0, 0.2, 0.2, 0.05, ode_method='rk4', streaming=streaming)
    col.add_species('DIC', theta=0.8, D=1.0, init_conc=1.8, bc_top_value=1.8, bc_bot_value=1.8,
                    bc_top_type='dirichlet', bc_bot_type='dirichlet')
    col.add_species('Bg', theta=0.8, D=1.0, init_conc=0.25, bc_top_value=0.0, bc_bot_value=0.0,
                    bc_top_type='flux', bc_bot_type='flux', negative_policy='allow')
    col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
    col.add_background_charge('Bg')
    if not streaming:
        col.solve(verbose=False)
    else:
        col.step(0.05)
    return col


def test_l1_batch_plot_titles_for_ph_temperature_and_species(unit_label_models):
    _, models = unit_label_models
    batch = models['batch']
    try:
        ax_ph = batch.plot('pH')
        assert ax_ph.get_title() == 'pH'
        plt.close('all')
        ax_t = batch.plot('Temperature')
        assert ax_t.get_title() == 'Temperature'
        plt.close('all')
        ax_a = batch.plot('A')
        assert ax_a.get_title() == 'A concentration'
    finally:
        plt.close('all')


def test_l2_delta_contour_levels_and_zero_field_guard(monkeypatch):
    captured = []
    real_contourf = plt.contourf

    def record(*args, **kwargs):
        captured.append((args[2], kwargs.get('levels')))
        return real_contourf(*args, **kwargs)

    monkeypatch.setattr(plt, 'contourf', record)

    # Non-zero delta field: exact +/- peak with no +0.1 padding
    col = Column(1.0, 0.2, 0.2, 0.05, ode_method='rk4')
    col.add_species('A', theta=1.0, D=0.5, init_conc=1.0, bc_top_value=0.0, bc_top_type='dirichlet',
                    bc_bot_value=0.0, bc_bot_type='flux')
    col.add_species('B', theta=1.0, D=0.0, init_conc=0.5, bc_top_value=0.0, bc_top_type='flux',
                    bc_bot_value=0.0, bc_bot_type='flux', int_transport=False)
    col.solve(verbose=False)
    col.constants['Ks'] = 0.1

    try:
        col.contour_plot_of_delta('A')
        z_a, levels_a = captured[-1]
        peak = float(np.max(np.abs(z_a)))
        assert peak > 0
        np.testing.assert_allclose([levels_a[0], levels_a[-1]], [-peak, peak], rtol=1e-15)

        # All-zero delta field: +/- 1e-30 guard
        col.contour_plot_of_delta('B')
        z_b, levels_b = captured[-1]
        assert float(np.max(np.abs(z_b))) == 0.0
        np.testing.assert_allclose([levels_b[0], levels_b[-1]], [-1e-30, 1e-30], rtol=1e-15)

        # Saturation index keeps +0.1 padding
        col.plot_saturation_index('A', 'B', 'Ks')
        z_si, levels_si = captured[-1]
        lim_si = float(np.max(np.abs(z_si)))
        np.testing.assert_allclose([levels_si[0], levels_si[-1]], [-lim_si - 0.1, lim_si + 0.1], rtol=1e-15)
    finally:
        plt.close('all')


def test_l3_legacy_plotters_accept_diagnostics():
    col = _carbonate_column(streaming=False)
    hco3 = col.diagnostics['HCO3']['concentration']

    batch = Batch(0.2, 0.05, ode_method='rk4')
    batch.add_species('DIC', 1.8)
    batch.add_species('Bg', 0.25, negative_policy='allow')
    batch.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
    batch.add_background_charge('Bg')
    batch.solve(verbose=False)

    try:
        ax_p = col.plot_profile('HCO3')
        np.testing.assert_array_equal(ax_p.lines[0].get_xdata(), hco3[:, -1])
        plt.close('all')

        ax_c = col.contour_plot('HCO3')
        assert ax_c is not None
        plt.close('all')

        ax_d = col.plot_depths('HCO3', depths=[0.0, 0.4])
        np.testing.assert_array_equal(ax_d.lines[0].get_ydata(), hco3[0])
        plt.close('all')

        ax_t = col.plot_times('HCO3', time_slices=[0.05, 0.2])
        np.testing.assert_array_equal(ax_t.lines[0].get_xdata(), hco3[:, 1])
        plt.close('all')

        ax_delta = col.contour_plot_of_delta('HCO3')
        assert ax_delta is not None
        plt.close('all')

        ax_b = batch.plot('HCO3')
        np.testing.assert_array_equal(ax_b.lines[0].get_ydata(), batch.diagnostics['HCO3']['concentration'][0])
        plt.close('all')

        with pytest.raises(KeyError):
            col.plot_profile('NOPE')
        with pytest.raises(KeyError):
            col.contour_plot_of_delta('NOPE')
    finally:
        plt.close('all')


def test_l4_legacy_ax_parameter_and_no_tight_layout_warning():
    import warnings
    from porousmedialab import plotter

    batch = Batch(0.3, 0.05, ode_method='rk4')
    batch.add_species('A', 1.0)
    batch.add_species('B', 0.0)
    batch.rates['R'] = 'A'
    batch.dcdt.update(A='-R', B='R')
    batch.solve(verbose=False)
    batch.reconstruct_rates()

    col = Column(1.0, 0.2, 0.3, 0.05, ode_method='rk4')
    col.add_species('A', theta=1.0, D=0.5, init_conc=1.0, bc_top_value=1.0, bc_top_type='dirichlet',
                    bc_bot_value=0.0, bc_bot_type='flux')
    col.add_species('B', theta=1.0, D=0.5, init_conc=0.2, bc_top_value=0.2, bc_top_type='dirichlet',
                    bc_bot_value=0.0, bc_bot_type='flux')
    col.rates['R'] = 'A'
    col.dcdt.update(A='-R', B='R')
    col.solve(verbose=False)
    col.reconstruct_rates()
    col.constants['Ks'] = 0.1

    calls = [
        lambda ax: plotter.custom_plot(col, [0, 1], [1, 2], ax=ax),
        lambda ax: plotter.plot_batch_rate(batch, 'R', ax=ax),
        lambda ax: plotter.plot_batch_delta(batch, 'A', ax=ax),
        lambda ax: plotter.saturation_index_countour(col, 'A', 'B', 'Ks', ax=ax),
        lambda ax: plotter.plot_depth_index(batch, 'A', ax=ax),
        lambda ax: plotter.plot_depths(col, 'A', depths=[0.0, 0.4], ax=ax),
        lambda ax: plotter.plot_times(col, 'A', time_slices=[0.05, 0.2], ax=ax),
        lambda ax: plotter.plot_profile(col, 'A', ax=ax),
        lambda ax: plotter.contour_plot(col, 'A', ax=ax),
        lambda ax: plotter.contour_plot_of_rates(col, 'R', ax=ax),
        lambda ax: plotter.contour_plot_of_delta(col, 'A', ax=ax),
    ]
    try:
        for fn in calls:
            fig, ax = plt.subplots()
            before = len(plt.get_fignums())
            returned = fn(ax)
            assert returned is ax
            assert len(plt.get_fignums()) == before
            assert len(ax.lines) > 0 or len(ax.collections) > 0
            plt.close(fig)

        # plot_profile(ax=...) on constrained figure must not warn (no tight_layout)
        fig_c, ax_c = plt.subplots(constrained_layout=True)
        with warnings.catch_warnings():
            warnings.simplefilter('error')
            returned = col.plot_profile('A', ax=ax_c)
            assert returned is ax_c
        plt.close(fig_c)
    finally:
        plt.close('all')


def test_l5_plot_all_return_lists_and_reject_ax(unit_label_models):
    import re
    from porousmedialab import plotter

    _, models = unit_label_models
    batch, col = models['batch'], models['column']
    try:
        all_helpers = [
            (plotter.plot_batch_rates, batch),
            (plotter.plot_batch_deltas, batch),
            (plotter.plot_fractions, batch),
            (plotter.all_plot_depth_index, batch),
            (plotter.plot_profiles, col),
            (plotter.plot_contourplots, col),
            (plotter.plot_contourplots_of_rates, col),
            (plotter.plot_contourplots_of_deltas, col),
        ]
        for fn, target in all_helpers:
            plt.close('all')
            axes = fn(target)
            assert isinstance(axes, list)
            assert len(axes) == len(plt.get_fignums())
            assert len(axes) >= 1
            for ax in axes:
                assert isinstance(ax, matplotlib.axes.Axes)

        forwarding_helpers = [
            ('plot_batch_rates', plotter.plot_batch_rates, batch),
            ('plot_batch_deltas', plotter.plot_batch_deltas, batch),
            ('all_plot_depth_index', plotter.all_plot_depth_index, batch),
            ('plot_contourplots', plotter.plot_contourplots, col),
            ('plot_contourplots_of_rates', plotter.plot_contourplots_of_rates, col),
            ('plot_contourplots_of_deltas', plotter.plot_contourplots_of_deltas, col),
        ]
        fig, ax = plt.subplots()
        for name, fn, target in forwarding_helpers:
            msg = f"{name}() draws one figure per item and does not accept ax"
            with pytest.raises(TypeError, match=f'^{re.escape(msg)}$'):
                fn(target, ax=ax)
        plt.close(fig)
    finally:
        plt.close('all')


def test_l6_default_depths_and_times_on_short_and_long_domains():
    short_col, _ = _column_with_values('C', tend=0.3, dt=0.1)
    long_col = Column(length=5.0, dx=1.0, tend=5.0, dt=1.0)
    long_col.add_species('C', theta=1.0, D=0.0, init_conc=1.0, bc_top_value=1.0, bc_top_type='dirichlet',
                         bc_bot_value=1.0, bc_bot_type='dirichlet', int_transport=False)
    long_col.solve(verbose=False)

    try:
        ax_sd = short_col.plot_depths('C')
        assert [ln.get_label() for ln in ax_sd.lines] == ['0', '0.1', '0.2', '0.3']
        plt.close('all')

        ax_ld = long_col.plot_depths('C')
        assert [ln.get_label() for ln in ax_ld.lines] == ['0', '1', '2', '3', '4']
        plt.close('all')

        ax_st = short_col.plot_times('C')
        assert len(ax_st.lines) == 4
        assert [ln.get_label() for ln in ax_st.lines] == ['at time: 0.00 ', 'at time: 0.10 ',
                                                          'at time: 0.20 ', 'at time: 0.30 ']
        plt.close('all')

        ax_lt = long_col.plot_times('C')
        assert [ln.get_label() for ln in ax_lt.lines] == ['at time: 0.00 ', 'at time: 1.00 ',
                                                          'at time: 2.00 ', 'at time: 3.00 ', 'at time: 4.00 ']
        plt.close('all')

        with pytest.raises(ValueError, match='Depth'):
            short_col.plot_depths('C', depths=[5.0])
        with pytest.raises(ValueError, match='Time'):
            short_col.plot_times('C', time_slices=[5.0])
    finally:
        plt.close('all')


def test_l7_saturation_alias_and_column_plot_fractions():
    from porousmedialab import plotter

    assert plotter.saturation_index_contour is plotter.saturation_index_countour

    # Legacy acid Column (no 'alpha' stored on species)
    col_legacy = Column(1.0, 0.2, 0.2, 0.05, ode_method='rk4')
    for name, init in (('HAc', 0.01), ('Ac', 0.0), ('Na', 0.002)):
        col_legacy.add_species(name, theta=1.0, D=0.5, init_conc=init, bc_top_value=init,
                               bc_top_type='dirichlet', bc_bot_value=0.0, bc_bot_type='flux')
    col_legacy.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
    col_legacy.add_ion('Na', charge=1)
    col_legacy.solve(verbose=False)

    # Carbonate total='DIC' Column (alpha on diagnostics)
    col_tot = _carbonate_column(streaming=False)

    try:
        axes_leg = col_legacy.plot_fractions(idx=2)
        assert len(axes_leg) == 1
        lines = axes_leg[0].lines
        assert [ln.get_label() for ln in lines] == ['HAc', 'Ac']
        np.testing.assert_allclose(sum(ln.get_ydata() for ln in lines), 1.0, rtol=1e-12)
        plt.close('all')

        axes_tot = col_tot.plot_fractions(idx=2)
        assert len(axes_tot) == 1
        diag_lines = axes_tot[0].lines
        assert [ln.get_label() for ln in diag_lines] == ['H2CO3', 'HCO3', 'CO3']
        for ln, name in zip(diag_lines, ('H2CO3', 'HCO3', 'CO3')):
            np.testing.assert_array_equal(ln.get_ydata(), col_tot.diagnostics[name]['alpha'][2])
    finally:
        plt.close('all')


def test_l8_streaming_guards_on_legacy_plotters():
    import re
    from porousmedialab import plotter

    s_batch = Batch(0.2, 0.05, ode_method='rk4', streaming=True)
    s_batch.add_species('A', 1.0)
    s_batch.rates['R'] = 'A'
    s_batch.dcdt['A'] = '-R'
    s_batch.step(0.05)

    s_col = Column(1.0, 0.2, 0.2, 0.05, ode_method='rk4', streaming=True)
    s_col.add_species('A', theta=1.0, D=0.5, init_conc=1.0, bc_top_value=1.0, bc_top_type='dirichlet',
                      bc_bot_value=0.0, bc_bot_type='flux')
    s_col.add_species('B', theta=1.0, D=0.5, init_conc=0.2, bc_top_value=0.2, bc_top_type='dirichlet',
                      bc_bot_value=0.0, bc_bot_type='flux')
    s_col.rates['R'] = 'A'
    s_col.dcdt.update(A='-R', B='R')
    s_col.step(0.05)
    s_col.constants['Ks'] = 0.1

    hint = (
        ". Streaming models keep only the current profile: record the run with "
        "porousmedialab.Recorder and plot it with porousmedialab.plot"
    )
    guarded = [
        ('plot_batch_rates', lambda: plotter.plot_batch_rates(s_batch)),
        ('plot_batch_rate', lambda: plotter.plot_batch_rate(s_batch, 'R')),
        ('plot_batch_deltas', lambda: plotter.plot_batch_deltas(s_batch)),
        ('plot_batch_delta', lambda: plotter.plot_batch_delta(s_batch, 'A')),
        ('saturation_index_contour', lambda: plotter.saturation_index_countour(s_col, 'A', 'B', 'Ks')),
        ('plot_fractions', lambda: plotter.plot_fractions(s_batch)),
        ('all_plot_depth_index', lambda: plotter.all_plot_depth_index(s_batch)),
        ('plot_depth_index', lambda: plotter.plot_depth_index(s_batch, 'A')),
        ('plot_depths', lambda: plotter.plot_depths(s_col, 'A')),
        ('plot_times', lambda: plotter.plot_times(s_col, 'A')),
        ('plot_contourplots', lambda: plotter.plot_contourplots(s_col)),
        ('contour_plot', lambda: plotter.contour_plot(s_col, 'A')),
        ('plot_contourplots_of_rates', lambda: plotter.plot_contourplots_of_rates(s_col)),
        ('contour_plot_of_rates', lambda: plotter.contour_plot_of_rates(s_col, 'R')),
        ('plot_contourplots_of_deltas', lambda: plotter.plot_contourplots_of_deltas(s_col)),
        ('contour_plot_of_delta', lambda: plotter.contour_plot_of_delta(s_col, 'A')),
    ]
    try:
        for op, call in guarded:
            before = list(plt.get_fignums())
            expected = f"{op}() requires streaming=False{hint}"
            with pytest.raises(RuntimeError, match=f'^{re.escape(expected)}$'):
                call()
            assert list(plt.get_fignums()) == before

        # Unguarded helpers still work on streaming models
        ax_p = s_col.plot_profile('A')
        np.testing.assert_array_equal(ax_p.lines[0].get_xdata(), s_col.profiles['A'])
        axes_all = s_col.plot_profiles()
        assert len(axes_all) == len(s_col.species)
        ax_custom = s_col.custom_plot([0, 1], [1, 2])
        assert ax_custom is not None
    finally:
        plt.close('all')
