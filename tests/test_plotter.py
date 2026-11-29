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
