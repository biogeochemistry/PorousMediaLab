"""Contract tests for porousmedialab.plot (P1-P16)."""

import ast
import os
from pathlib import Path
import re
import subprocess
import sys
import warnings

import matplotlib
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from porousmedialab import (
    Batch,
    Calibrator,
    Column,
    Fixed,
    NoFlux,
    Recorder,
    Reservoir,
    TotalFlux,
    _monolithic,
    plot,
)
from porousmedialab.lab import Lab

matplotlib.use('Agg')
import matplotlib.colors as mcolors  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402


REPO_ROOT = Path(__file__).resolve().parents[1]
UNITS_COL = {'length': 'cm', 'time': 'yr', 'concentration': 'mmol/L'}
UNITS_BATCH = {'time': 'yr', 'concentration': 'mmol/L'}


def _assert_bitwise(actual, expected):
    a = np.asarray(actual)
    b = np.asarray(expected)
    assert a.shape == b.shape
    assert a.dtype == b.dtype
    assert a.tobytes() == b.tobytes()


def _make_hist_col(*, streaming=False, units=UNITS_COL):
    col = Column(
        1.0, 0.1, 0.2, 0.01,
        porosity=lambda z: 0.8 - 0.3 * z,
        ode_method='rk4',
        splitting='lie',
        streaming=streaming,
        units=units,
    )
    col.add_species('O2', D=1.0, init_conc=0.3, phase='aqueous', top=Fixed(0.3), bottom=NoFlux())
    col.add_species('OM', init_conc=2.0, phase='solid', density=2.5, mobile=False)
    col.add_species('DIC', D=1.0, init_conc=1.8, phase='aqueous', top=Fixed(1.8), bottom=NoFlux())
    col.add_species('Bg', D=1.0, init_conc=0.25, phase='aqueous', top=NoFlux(), bottom=NoFlux(),
                    negative_policy='allow')
    col.add_nonlocal_exchange('O2', 2.0 * np.exp(-col.x), c0='top')
    col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
    col.add_background_charge('Bg')
    col.constants.update(k=3.0, km=0.05)
    col.add_reaction('R', 'OM + O2 -> DIC', 'k * OM * O2 / (km + O2)', per='solid')
    return col


def _make_mono_reservoir_col():
    col = Column(
        2.0, 0.2, 0.1, 0.02,
        streaming=True,
        ode_method='batched_stiff',
        coupling='monolithic',
        reaction_backend='numpy',
        ph_coupling='implicit',
        advection='auto',
        negative_policy='raise',
        porosity=lambda z: 0.9 - 0.1 * z / 2.0,
        rtol=1e-6,
        atol=1e-10,
        units=UNITS_COL,
    )
    col.add_species('O2', D=120.0, w=0.4, init_conc=0.1, phase='aqueous',
                    top=Reservoir(5.0, conc=0.25, source=0.05), bottom=Fixed(0.02))
    col.add_species('DIC', D=70.0, w=0.4, init_conc=1.8, phase='aqueous',
                    top=Reservoir(5.0, conc=1.8, source=0.0), bottom=NoFlux())
    col.add_species('Bg', D=70.0, w=0.4, init_conc=0.25, phase='aqueous',
                    top=Reservoir(5.0, conc=0.25, source=0.0), bottom=NoFlux(),
                    negative_policy='allow')
    col.add_species('OM', D=5.0, w=0.2, init_conc=3.0, phase='solid', density=2.4,
                    top=TotalFlux(4.0), bottom=NoFlux())
    col.add_species('Acc', theta=1.0, init_conc=0.0, mobile=False)
    col.add_nonlocal_exchange('O2', 4.0 * np.exp(-col.x), c0='top')
    col.add_nonlocal_exchange('DIC', 2.0 * np.exp(-col.x), c0='top')
    col.add_nonlocal_exchange('Bg', 1.5 * np.exp(-col.x), c0='top')
    col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
    col.add_background_charge('Bg')
    col.constants.update(k_om=12.0, km_o2=0.03)
    col.add_reaction('r_om', 'OM + O2 -> DIC + Acc',
                     'k_om * OM * O2 / (km_o2 + O2) * (1.0 + 0.1 * H2CO3 / (1e-6 + HCO3))',
                     per='solid')
    return col


@pytest.fixture(scope='module')
def hist_col():
    col = _make_hist_col(streaming=False, units=UNITS_COL)
    col.solve(verbose=False)
    return col


@pytest.fixture(scope='module')
def hist_col_nounits():
    col = _make_hist_col(streaming=False, units=None)
    col.solve(verbose=False)
    return col


@pytest.fixture(scope='module')
def hist_batch1():
    b = Batch(0.5, 0.05, ode_method='rk4', units=UNITS_BATCH)
    b.add_species('A', 1.0)
    b.add_species('B', 0.0)
    b.constants['k'] = 1.5
    b.rates['R'] = 'k * A'
    b.dcdt.update(A='-R', B='R')
    b.solve(verbose=False)
    return b


@pytest.fixture(scope='module')
def hist_batch3():
    b = Batch(0.5, 0.05, N=3, ode_method='rk4', units=UNITS_BATCH)
    b.add_species('A', np.array([1.0, 2.0, 3.0]))
    b.add_species('B', np.array([0.0, 0.5, 1.0]))
    b.constants['k'] = 1.5
    b.rates['R'] = 'k * A'
    b.dcdt.update(A='-R', B='R')
    b.solve(verbose=False)
    return b


@pytest.fixture(scope='module')
def rec_split():
    col = _make_hist_col(streaming=True, units=UNITS_COL)
    rec = Recorder(col, every=1)
    for _ in range(20):
        rec.append(col.step(0.01))
    return rec


@pytest.fixture(scope='module')
def rec_mono():
    col = _make_mono_reservoir_col()
    rec = Recorder(col, every=1)
    for _ in range(5):
        rec.append(col.step(0.02))
    return rec


@pytest.fixture(scope='module')
def rec_batch3():
    b = Batch(0.5, 0.05, N=3, ode_method='rk4', streaming=True, units=UNITS_BATCH)
    b.add_species('A', np.array([1.0, 2.0, 3.0]))
    b.add_species('B', np.array([0.0, 0.5, 1.0]))
    b.constants['k'] = 1.5
    b.rates['R'] = 'k * A'
    b.dcdt.update(A='-R', B='R')
    rec = Recorder(b, every=1)
    for _ in range(5):
        rec.append(b.step(0.05))
    return rec


def _make_fitted_batch():
    b = Batch(1.0, 0.05, ode_method='rk4', units=UNITS_BATCH)
    b.add_species('A', 1.0)
    b.add_species('B', 0.0)
    b.constants['k'] = 1.2
    b.rates['R'] = 'k * A'
    b.dcdt.update(A='-R', B='R')
    b.solve(verbose=False)
    t_obs = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
    idx = [0, 5, 10, 15, 20]
    a_obs = b.species['A']['concentration'][0, idx] + np.array([0.0, 0.01, -0.01, 0.005, -0.005])
    b_obs = b.species['B']['concentration'][0, idx] + np.array([0.0, -0.01, 0.01, -0.005, 0.005])

    b.constants['k'] = 0.6
    cal = Calibrator(b)
    cal.add_parameter('k', 0.05, 5.0)
    cal.add_measurement('A', a_obs, t_obs, sigma=0.05)
    cal.add_measurement('B', b_obs, t_obs)
    cal.run(method='least_squares')
    return cal


@pytest.fixture(scope='module')
def fitted():
    return _make_fitted_batch()


# P1: Lazy export and import isolation (M7, M10, M11)
def test_p1_lazy_export_and_import_isolation():
    env = {**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONPATH': str(REPO_ROOT)}
    subprocess.run([sys.executable, '-c', """
import sys
import porousmedialab

for mod in ('matplotlib', 'porousmedialab.plot', 'porousmedialab.plotter', 'porousmedialab.recorder'):
    assert mod not in sys.modules, mod
assert 'plot' in porousmedialab.__all__
assert 'plot' in dir(porousmedialab)

mod_attr = porousmedialab.plot
assert mod_attr is sys.modules['porousmedialab.plot']
from porousmedialab import plot as mod_from
assert mod_from is mod_attr
"""], check=True, cwd=REPO_ROOT, env=env)

    subprocess.run([sys.executable, '-c', """
import sys
import porousmedialab.plot

forbidden = (
    'pandas', 'seaborn', 'xarray',
    'porousmedialab.plotter', 'porousmedialab.export',
    'porousmedialab.column', 'porousmedialab.batch',
)
for mod in forbidden:
    assert mod not in sys.modules, mod
"""], check=True, cwd=REPO_ROOT, env=env)

    tree = ast.parse((REPO_ROOT / 'porousmedialab' / 'plot.py').read_text(encoding='utf-8'))
    forbidden_roots = {'pandas', 'seaborn', 'xarray'}
    forbidden_pml = {'plotter', 'export', 'column', 'batch'}
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split('.')[0]
                assert root not in forbidden_roots
                assert not any(alias.name == f'porousmedialab.{sub}' for sub in forbidden_pml)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ''
            assert mod.split('.')[0] not in forbidden_roots
            assert not any(mod == f'porousmedialab.{sub}' for sub in forbidden_pml)
            if mod == 'porousmedialab':
                for alias in node.names:
                    assert alias.name not in forbidden_pml


# P2: Return types and figure counts
def test_p2_return_types_and_figure_counts(hist_col, rec_mono, fitted):
    try:
        calls = [
            lambda ax: plot.time_depth(hist_col, 'O2', ax=ax),
            lambda ax: plot.profiles(hist_col, 'O2', ax=ax),
            lambda ax: plot.timeseries(hist_col, 'O2', ax=ax),
            lambda ax: plot.boundary_fluxes(hist_col, 'O2', ax=ax),
            lambda ax: plot.budget(rec_mono, 'O2', ax=ax),
            lambda ax: plot.closure(hist_col, ax=ax),
            lambda ax: plot.pathways(hist_col, ax=ax),
        ]
        for call in calls:
            fig, existing_ax = plt.subplots()
            before = len(plt.get_fignums())
            returned = call(existing_ax)
            assert returned is existing_ax
            assert len(plt.get_fignums()) == before
            plt.close(fig)

            before = len(plt.get_fignums())
            created_ax = call(None)
            assert isinstance(created_ax, matplotlib.axes.Axes)
            assert len(plt.get_fignums()) == before + 1
            plt.close(created_ax.figure)

        fig_p, axes_p = plot.panel(hist_col, ['O2', 'OM', 'DIC'], kind='profiles', ncols=2)
        assert isinstance(fig_p, matplotlib.figure.Figure)
        assert isinstance(axes_p, np.ndarray) and axes_p.shape == (3,)
        plt.close(fig_p)

        fig_f1, axes_f1 = plot.fit(fitted, residuals=True)
        assert isinstance(fig_f1, matplotlib.figure.Figure)
        assert axes_f1.shape == (2, 2)
        plt.close(fig_f1)

        fig_f2, axes_f2 = plot.fit(fitted, residuals=False)
        assert isinstance(fig_f2, matplotlib.figure.Figure)
        assert axes_f2.shape == (2,)
        plt.close(fig_f2)
    finally:
        plt.close('all')


# P3: Depth inversion idempotency and positive coordinates (M1)
def test_p3_depth_inverted_and_positive(hist_col):
    try:
        ax_td = plot.time_depth(hist_col, 'O2')
        assert ax_td.yaxis_inverted()
        plt.close(ax_td.figure)

        fig, ax = plt.subplots()
        plot.profiles(hist_col, 'O2', times=[0.0], ax=ax)
        assert ax.yaxis_inverted()
        assert_array_equal(ax.lines[0].get_ydata(), hist_col.x)
        assert np.all(ax.lines[0].get_ydata() >= 0)
        # Second call on same Axes must keep y-axis inverted (M1)
        plot.profiles(hist_col, 'O2', times=[0.1], ax=ax)
        assert ax.yaxis_inverted()
    finally:
        plt.close('all')


# P4: Exact labels with and without units (M5)
def test_p4_exact_labels(hist_col, hist_col_nounits, rec_mono, rec_batch3, fitted):
    try:
        ax = plot.time_depth(hist_col, 'O2')
        assert ax.get_xlabel() == 'Time, yr'
        assert ax.get_ylabel() == 'Depth, cm'
        assert ax.get_title() == 'O2'
        assert ax.figure.axes[-1].get_ylabel() == 'O2, mmol/L'
        plt.close(ax.figure)

        ax_ph = plot.time_depth(hist_col, 'pH')
        assert ax_ph.figure.axes[-1].get_ylabel() == 'pH'
        plt.close(ax_ph.figure)

        ax_diag = plot.profiles(hist_col, 'HCO3')
        assert ax_diag.get_xlabel() == 'HCO3, mmol/L'
        assert ax_diag.get_ylabel() == 'Depth, cm'
        plt.close(ax_diag.figure)

        ax_nu = plot.time_depth(hist_col_nounits, 'O2')
        assert ax_nu.get_xlabel() == 'Time'
        assert ax_nu.get_ylabel() == 'Depth'
        assert ax_nu.figure.axes[-1].get_ylabel() == 'O2'
        plt.close(ax_nu.figure)

        flux_cases = [
            ('top', 'out', True, 'SWI flux (positive out of sediment), cm*mmol/L/yr'),
            ('top', 'in', True, 'SWI flux (positive into sediment), cm*mmol/L/yr'),
            ('top', 'out', False, 'SWI cumulative exchange (positive out of sediment), cm*mmol/L'),
            ('bottom', 'out', True, 'Bottom flux (positive out of sediment), cm*mmol/L/yr'),
            ('bottom', 'in', False, 'Bottom cumulative exchange (positive into sediment), cm*mmol/L'),
            ('both', 'out', True, 'Boundary flux (positive out of sediment), cm*mmol/L/yr'),
            ('both', 'in', False, 'Boundary cumulative exchange (positive into sediment), cm*mmol/L'),
        ]
        for side, positive, rate, expected_ylabel in flux_cases:
            ax_f = plot.boundary_fluxes(hist_col, 'O2', side=side, positive=positive, rate=rate)
            assert ax_f.get_ylabel() == expected_ylabel
            plt.close(ax_f.figure)

        ax_f_nu = plot.boundary_fluxes(hist_col_nounits, 'O2', side='both', positive='in', rate=False)
        assert ax_f_nu.get_ylabel() == 'Boundary cumulative exchange (positive into sediment)'
        plt.close(ax_f_nu.figure)

        ax_bs = plot.budget(rec_mono, 'O2', scope='sediment', rate=False)
        assert ax_bs.get_ylabel() == 'Cumulative amount (positive adds to sediment), cm*mmol/L'
        assert ax_bs.get_title() == 'O2 budget (sediment)'
        plt.close(ax_bs.figure)

        ax_br = plot.budget(rec_mono, 'O2', scope='reservoir', rate=True)
        assert ax_br.get_ylabel() == 'Step-mean rate (positive adds to reservoir), cm*mmol/L/yr'
        plt.close(ax_br.figure)

        ax_bc = plot.budget(rec_mono, 'O2', scope='combined', rate=False)
        assert ax_bc.get_ylabel() == 'Cumulative amount (positive adds to sediment + reservoir), cm*mmol/L'
        plt.close(ax_bc.figure)

        ax_bb = plot.budget(rec_batch3, 'A', scope='sediment', rate=False)
        assert ax_bb.get_ylabel() == 'Cumulative amount (positive adds to inventory), mmol/L'
        plt.close(ax_bb.figure)

        ax_pr = plot.pathways(hist_col, rate=True)
        assert ax_pr.get_ylabel() == 'Depth-integrated rate, cm*mmol/L/yr'
        assert ax_pr.get_title() == 'Reaction pathways'
        plt.close(ax_pr.figure)

        ax_pa = plot.pathways(hist_col_nounits, rate=False)
        assert ax_pa.get_ylabel() == 'Cumulative reaction amount'
        plt.close(ax_pa.figure)

        ax_cl1 = plot.closure(hist_col)
        assert ax_cl1.get_ylabel() == 'Relative residual'
        plt.close(ax_cl1.figure)

        ax_cl2 = plot.closure(rec_mono)
        assert ax_cl2.get_ylabel() == 'Relative residual per step'
        assert ax_cl2.get_xlabel() == 'Time, yr'
        plt.close(ax_cl2.figure)

        fig_f, axes_f = plot.fit(fitted, residuals=True)
        assert axes_f[0, 1].get_ylabel() == '(model - observed) / sigma'
        assert axes_f[1, 1].get_ylabel() == 'model - observed, mmol/L'
        plt.close(fig_f)
    finally:
        plt.close('all')


# P5: Unit conversion (M24)
def test_p5_unit_conversions(hist_col, hist_col_nounits):
    try:
        ax_yr = plot.boundary_fluxes(hist_col, 'O2', side='top', rate=True)
        ax_d = plot.boundary_fluxes(hist_col, 'O2', side='top', rate=True, time_unit='d')
        assert_allclose(ax_d.lines[0].get_xdata(), ax_yr.lines[0].get_xdata() * 365.25, rtol=1e-15, atol=0)
        assert_allclose(ax_d.lines[0].get_ydata(), ax_yr.lines[0].get_ydata() / 365.25, rtol=1e-15, atol=0)
        assert ax_d.get_xlabel() == 'Time, d'
        assert ax_d.get_ylabel() == 'SWI flux (positive out of sediment), cm*mmol/L/d'
        plt.close(ax_yr.figure)
        plt.close(ax_d.figure)

        ax_p = plot.profiles(hist_col, 'O2', times=[0.1], depth_unit='m')
        assert_allclose(ax_p.lines[0].get_ydata(), hist_col.x * 0.01, rtol=1e-15, atol=0)
        assert ax_p.get_ylabel() == 'Depth, m'
        plt.close(ax_p.figure)

        with pytest.raises(
            ValueError,
            match=re.escape("time_unit='d' needs a declared model time unit, for example units={'time': 'yr'}"),
        ):
            plot.timeseries(hist_col_nounits, 'O2', time_unit='d')

        with pytest.raises(
            ValueError,
            match=re.escape("depth_unit='m' needs a declared model length unit, for example units={'length': 'cm'}"),
        ):
            plot.profiles(hist_col_nounits, 'O2', depth_unit='m')

        with pytest.raises(ValueError, match="Cannot convert 'cm'"):
            plot.profiles(hist_col, 'O2', depth_unit='yr')
    finally:
        plt.close('all')


# P6: time_depth mesh, robust, symmetric, norm, contours, NaN masking
def test_p6_time_depth_contracts(hist_col, rec_split):
    try:
        ax = plot.time_depth(hist_col, 'O2')
        mesh = ax.collections[0]
        _assert_bitwise(np.asarray(mesh.get_array()).ravel(), hist_col.species['O2']['concentration'].ravel())
        assert ax.figure.axes[-1].get_ylabel() == 'O2, mmol/L'
        plt.close(ax.figure)

        ax_rob = plot.time_depth(hist_col, 'O2', robust=True)
        z = hist_col.species['O2']['concentration']
        lo, hi = np.percentile(z[np.isfinite(z)], [2, 98])
        assert_allclose(ax_rob.collections[0].get_clim(), (lo, hi), rtol=1e-15)
        plt.close(ax_rob.figure)

        ax_sym = plot.time_depth(hist_col, 'O2', symmetric=True)
        lim = float(np.max(np.abs(z)))
        assert_allclose(ax_sym.collections[0].get_clim(), (-lim, lim), rtol=1e-15)
        assert ax_sym.collections[0].cmap.name == 'RdBu_r'
        plt.close(ax_sym.figure)

        with pytest.raises(ValueError, match='norm cannot be combined with robust=True or symmetric=True'):
            plot.time_depth(hist_col, 'O2', norm=mcolors.Normalize(0, 1), robust=True)

        ax_cnt = plot.time_depth(hist_col, 'O2', contours=5)
        # pcolormesh + contour collections (matplotlib >= 3.8 uses QuadContourSet)
        assert len(ax_cnt.collections) >= 2
        plt.close(ax_cnt.figure)

        # Recorder pH column 0 is NaN -> masked in mesh
        ax_ph = plot.time_depth(rec_split, 'pH')
        mesh_arr = ax_ph.collections[0].get_array()
        mask = np.ma.getmaskarray(mesh_arr).reshape(rec_split.concentration('pH').shape)
        assert np.all(mask[:, 0])
        assert not np.any(mask[:, 1:])
        plt.close(ax_ph.figure)

        # Fewer than 2 stored times raises
        col1 = _make_hist_col(streaming=True, units=UNITS_COL)
        rec1 = Recorder(col1)
        with pytest.raises(ValueError, match=re.escape('time_depth() needs at least two stored times')):
            plot.time_depth(rec1, 'O2')
    finally:
        plt.close('all')


# P7: profiles default indices, streaming, Recorder parity
def test_p7_profiles_contracts(hist_col, rec_split):
    try:
        ax = plot.profiles(hist_col, 'O2')
        assert len(ax.lines) == 5
        expected_indices = [0, 5, 10, 15, 20]
        for line, idx in zip(ax.lines, expected_indices):
            _assert_bitwise(line.get_xdata(), hist_col.species['O2']['concentration'][:, idx])
        plt.close(ax.figure)

        ax_sel = plot.profiles(hist_col, 'O2', times=[0.05, 0.15])
        assert len(ax_sel.lines) == 2
        _assert_bitwise(ax_sel.lines[0].get_xdata(), hist_col.species['O2']['concentration'][:, 5])
        _assert_bitwise(ax_sel.lines[1].get_xdata(), hist_col.species['O2']['concentration'][:, 15])
        plt.close(ax_sel.figure)

        with pytest.raises(ValueError, match='Time -0.1 is outside'):
            plot.profiles(hist_col, 'O2', times=[-0.1])

        # Recorder parity for k >= 1 (bitwise)
        ax_rec = plot.profiles(rec_split, 'O2', times=[0.05, 0.15])
        _assert_bitwise(ax_rec.lines[0].get_xdata(), hist_col.species['O2']['concentration'][:, 5])
        _assert_bitwise(ax_rec.lines[1].get_xdata(), hist_col.species['O2']['concentration'][:, 15])
        plt.close(ax_rec.figure)

        # Streaming model draws live profile with current_time label
        stream = _make_hist_col(streaming=True, units=UNITS_COL)
        stream.step(0.01)
        stream.step(0.01)
        ax_s = plot.profiles(stream, 'O2')
        assert len(ax_s.lines) == 1
        _assert_bitwise(ax_s.lines[0].get_xdata(), stream.profiles['O2'])
        assert ax_s.lines[0].get_label() == f't = {stream.current_time:g} yr'
        plt.close(ax_s.figure)

        ax_sd = plot.profiles(stream, 'HCO3')
        _assert_bitwise(ax_sd.lines[0].get_xdata(), stream.diagnostics['HCO3']['concentration'][:, -1])
        plt.close(ax_sd.figure)

        with pytest.raises(ValueError, match='A streaming model holds only its current profile'):
            plot.profiles(stream, 'O2', times=[0.01])

        # Empty coordinate list draws no artists and emits no Matplotlib legend warning (L1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            ax_empty = plot.profiles(hist_col, 'O2', times=[])
        assert len(ax_empty.lines) == 0
        assert ax_empty.get_legend() is None
        assert not [w for w in caught if 'No artists with labels' in str(w.message)]
        plt.close(ax_empty.figure)
    finally:
        plt.close('all')


# P8: timeseries on Column and Batch N=1 / N=3
def test_p8_timeseries_contracts(hist_col, hist_batch1, hist_batch3):
    try:
        ax_c = plot.timeseries(hist_col, 'O2')
        assert len(ax_c.lines) == 5
        assert ax_c.lines[0].get_label() == 'x = 0 cm'
        plt.close(ax_c.figure)

        ax_b1 = plot.timeseries(hist_batch1, 'A')
        assert ax_b1.lines[0].get_label() == 'A'
        _assert_bitwise(ax_b1.lines[0].get_ydata(), hist_batch1.species['A']['concentration'][0])
        plt.close(ax_b1.figure)

        ax_b3 = plot.timeseries(hist_batch3, 'A', cell=2)
        assert ax_b3.lines[0].get_label() == 'A, cell 2'
        _assert_bitwise(ax_b3.lines[0].get_ydata(), hist_batch3.species['A']['concentration'][2])
        plt.close(ax_b3.figure)

        with pytest.raises(ValueError, match='depths applies to a Column; use cell= for a Batch'):
            plot.timeseries(hist_batch1, 'A', depths=[0.0])
        with pytest.raises(ValueError, match='cell applies to a Batch; use depths= for a Column'):
            plot.timeseries(hist_col, 'O2', cell=1)
        with pytest.raises(ValueError, match=r'cell must be an integer in \[0, 3\), got 3'):
            plot.timeseries(hist_batch3, 'A', cell=3)

        # Empty coordinate list draws no artists and emits no Matplotlib legend warning (L1)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            ax_empty = plot.timeseries(hist_col, 'O2', depths=[])
        assert len(ax_empty.lines) == 0
        assert ax_empty.get_legend() is None
        assert not [w for w in caught if 'No artists with labels' in str(w.message)]
        plt.close(ax_empty.figure)
    finally:
        plt.close('all')


# P9: panel layout, sharey auto, validation before figure creation
def test_p9_panel_contracts(hist_col, hist_batch1):
    try:
        names = ['O2', 'OM', 'DIC', 'Bg', 'pH']
        fig, axes = plot.panel(hist_col, names, kind='profiles', ncols=3)
        assert axes.shape == (5,)
        assert len(fig.axes) == 5
        assert axes[0].get_shared_y_axes().joined(axes[0], axes[1])
        plt.close(fig)

        fig_ts, axes_ts = plot.panel(hist_col, ['O2', 'pH'], kind='timeseries', ncols=2)
        assert not axes_ts[0].get_shared_y_axes().joined(axes_ts[0], axes_ts[1])
        plt.close(fig_ts)

        with pytest.raises(TypeError, match='panel\\(\\) creates its own axes; do not pass ax'):
            plot.panel(hist_col, ['O2'], ax=None)

        before = list(plt.get_fignums())
        with pytest.raises(ValueError, match='needs a Column, got a Batch'):
            plot.panel(hist_batch1, kind='profiles')
        assert list(plt.get_fignums()) == before
    finally:
        plt.close('all')


# P10: boundary_fluxes exact values, positive sign flip, nonlocal, Recorder parity (M4)
def test_p10_boundary_fluxes_contracts(hist_col, rec_split, hist_batch1):
    try:
        ax_cum = plot.boundary_fluxes(hist_col, 'O2', side='both', positive='out', rate=False)
        lines = {line.get_label(): line for line in ax_cum.lines if not line.get_label().startswith('_')}
        assert list(lines) == ['top', 'nonlocal', 'top + nonlocal', 'bottom']
        f = hist_col.boundary_flux('O2', slice(1, None))
        nl = hist_col.nonlocal_exchange('O2', slice(1, None))
        _assert_bitwise(lines['top'].get_ydata(), np.concatenate(([0.0], np.cumsum(f.top_flux))))
        _assert_bitwise(lines['nonlocal'].get_ydata(), np.concatenate(([0.0], np.cumsum(nl))))
        _assert_bitwise(lines['bottom'].get_ydata(), np.concatenate(([0.0], np.cumsum(f.bottom_flux))))
        assert_allclose(
            lines['top + nonlocal'].get_ydata(),
            lines['top'].get_ydata() + lines['nonlocal'].get_ydata(),
            rtol=1e-14,
            atol=1e-15,
        )
        plt.close(ax_cum.figure)

        # rate=True matches boundary_flux(..., rate=True) bitwise
        ax_rate = plot.boundary_fluxes(hist_col, 'O2', side='top', positive='out', rate=True)
        f_rate = hist_col.boundary_flux('O2', slice(1, None), rate=True)
        rate_lines = {line.get_label(): line for line in ax_rate.lines if not line.get_label().startswith('_')}
        _assert_bitwise(rate_lines['top'].get_ydata(), np.concatenate(([f_rate.top_flux[0]], f_rate.top_flux)))

        # positive='in' negates every line (M4)
        ax_in = plot.boundary_fluxes(hist_col, 'O2', side='top', positive='in', rate=True)
        in_lines = {line.get_label(): line for line in ax_in.lines if not line.get_label().startswith('_')}
        for key in rate_lines:
            assert_allclose(in_lines[key].get_ydata(), -rate_lines[key].get_ydata(), rtol=0, atol=0)
        plt.close(ax_rate.figure)
        plt.close(ax_in.figure)

        # Species without nonlocal exchange omits nonlocal lines
        ax_dic = plot.boundary_fluxes(hist_col, 'DIC', side='top', rate=True)
        dic_labels = [line.get_label() for line in ax_dic.lines if not line.get_label().startswith('_')]
        assert dic_labels == ['top']
        plt.close(ax_dic.figure)

        # Recorder path equals ledger arrays and matches history within rtol=1e-12
        ax_rec = plot.boundary_fluxes(rec_split, 'O2', side='top', rate=False)
        rec_lines = {line.get_label(): line for line in ax_rec.lines if not line.get_label().startswith('_')}
        _assert_bitwise(
            rec_lines['top'].get_ydata(),
            np.concatenate(([0.0], np.cumsum(rec_split.ledger('top_flux', 'O2')))),
        )
        assert_allclose(
            rec_lines['top'].get_ydata(),
            np.concatenate(([0.0], np.cumsum(f.top_flux))),
            rtol=1e-12,
            atol=1e-15,
        )
        plt.close(ax_rec.figure)

        with pytest.raises(ValueError, match='needs a Column, got a Batch'):
            plot.boundary_fluxes(hist_batch1, 'A')
        with pytest.raises(ValueError, match="side must be 'top', 'bottom' or 'both'"):
            plot.boundary_fluxes(hist_col, 'O2', side='left')
        with pytest.raises(ValueError, match="positive must be 'out' or 'in'"):
            plot.boundary_fluxes(hist_col, 'O2', positive='up')
    finally:
        plt.close('all')


# P11: budget on rec_mono for all 3 scopes + zero-pandas monkeypatch + Batch N=3 cell (M6, M7)
def test_p11_budget_contracts(rec_mono, rec_batch3, hist_col, monkeypatch):
    def _forbid_pandas(*args, **kwargs):
        raise AssertionError('plot.budget() must not call pandas-returning Recorder methods')

    monkeypatch.setattr(Recorder, 'budget', _forbid_pandas)
    monkeypatch.setattr(Recorder, 'to_dataframe', _forbid_pandas)
    monkeypatch.setattr(Recorder, 'solver_stats', _forbid_pandas)

    try:
        for scope, change_lbl in (
            ('sediment', 'inventory change'),
            ('reservoir', 'reservoir change'),
            ('combined', 'total change'),
        ):
            ax = plot.budget(rec_mono, 'O2', scope=scope, rate=False)
            lines = {line.get_label(): line.get_ydata()
                     for line in ax.lines if not line.get_label().startswith('_')}
            assert change_lbl in lines
            assert 'residual' in lines
            # All-zero terms like henry must be omitted
            assert 'henry' not in lines
            change_step = np.diff(lines[change_lbl])
            resid_step = np.diff(lines['residual'])
            contrib_sum = sum(
                np.diff(vals)
                for lbl, vals in lines.items()
                if lbl not in (change_lbl, 'residual')
            )
            scale = max(
                float(np.max(np.abs(change_step))),
                float(np.max(sum(np.abs(vals) for lbl, vals in lines.items() if lbl != 'residual'))),
                1e-12,
            )
            assert_allclose(change_step, contrib_sum + resid_step, rtol=0, atol=1e-15 * scale)

            # Verify residual matches exact 166 formula
            d = rec_mono.ledger('inventory_end', 'O2') - rec_mono.ledger('inventory_start', 'O2')
            top = rec_mono.ledger('top_flux', 'O2')
            bot = rec_mono.ledger('bottom_flux', 'O2')
            nl = rec_mono.ledger('nonlocal_', 'O2')
            rxn = rec_mono.ledger('reaction_amounts', 'O2')
            clp = rec_mono.ledger('clamp_amounts', 'O2')
            hnr = rec_mono.ledger('henry_amounts', 'O2')
            ab = rec_mono.ledger('acid_base_amounts', 'O2')
            rd = rec_mono.ledger('reservoir_delta', 'O2')
            src = rec_mono.ledger('reservoir_source', 'O2')
            if scope == 'sediment':
                exp_res = d + (top + bot) + nl - (rxn + clp + hnr + ab)
            elif scope == 'reservoir':
                exp_res = rd - (top + nl + src)
                assert_allclose(np.diff(lines['source']), 0.05 * rec_mono.ledger('dt'), rtol=1e-15)
            else:
                exp_res = d + rd + bot - (src + rxn + clp + hnr + ab)
            assert_allclose(resid_step, exp_res, rtol=1e-14, atol=1e-16)
            plt.close(ax.figure)

        # History model raises exact TypeError
        with pytest.raises(
            TypeError,
            match=re.escape(
                'plot.budget() needs the per-step ledger of a Recorder; history models keep only '
                'run totals. Use plot.closure(model) for the run balance'
            ),
        ):
            plot.budget(hist_col, 'O2')

        # Batch N=3 cell selection
        ax_b = plot.budget(rec_batch3, 'A', cell=2)
        b_lines = {line.get_label(): line.get_ydata()
                   for line in ax_b.lines if not line.get_label().startswith('_')}
        exp_d2 = rec_batch3.ledger('inventory_end', 'A')[:, 2] - rec_batch3.ledger('inventory_start', 'A')[:, 2]
        assert_allclose(np.diff(b_lines['inventory change']), exp_d2, rtol=1e-15)
        plt.close(ax_b.figure)
    finally:
        plt.close('all')


# P12: closure on MassBalance, Lab, streaming Lab, Recorder, floor (M8)
def test_p12_closure_contracts(hist_col, rec_mono, rec_batch3):
    try:
        mb = hist_col.mass_balance()
        ax_m = plot.closure(hist_col, floor=1e-16)
        ax_mb = plot.closure(mb, floor=1e-16)
        assert ax_m.get_yscale() == 'log'
        h_m = [p.get_height() for p in ax_m.patches]
        h_mb = [p.get_height() for p in ax_mb.patches]
        assert_array_equal(h_m, h_mb)
        for patch, name in zip(ax_m.patches, mb.species):
            expected = max(float(np.max(mb.species[name].relative_residual)), 1e-16)
            assert patch.get_height() == expected
        plt.close(ax_m.figure)
        plt.close(ax_mb.figure)

        # Exact zero residual displays as floor (M8)
        zero_col = Column(1.0, 0.2, 0.1, 0.05)
        zero_col.add_species('C', theta=1.0, D=0.0, init_conc=1.0, top=NoFlux(), bottom=NoFlux(), int_transport=False)
        zero_col.solve(verbose=False)
        ax_z = plot.closure(zero_col, floor=1e-15)
        assert ax_z.patches[0].get_height() == 1e-15
        plt.close(ax_z.figure)

        # Recorder per-step closure (Column and Batch N=3)
        ax_rc = plot.closure(rec_mono, species=['O2'])
        assert ax_rc.get_yscale() == 'log'
        assert len(ax_rc.lines) == 2  # O2 + rtol reference
        plt.close(ax_rc.figure)

        ax_rb = plot.closure(rec_batch3, species=['A'])
        assert ax_rb.get_yscale() == 'log'
        plt.close(ax_rb.figure)

        # Streaming Lab works directly
        scol = _make_hist_col(streaming=True, units=UNITS_COL)
        scol.step(0.01)
        ax_sc = plot.closure(scol)
        assert ax_sc.get_yscale() == 'log'
        plt.close(ax_sc.figure)

        for bad_floor in (0, -1.0, np.nan, np.inf, True):
            with pytest.raises(ValueError, match='floor must be a positive finite number'):
                plot.closure(hist_col, floor=bad_floor)

        # Lab species validation and single-pass generator support (M1)
        ax_gen = plot.closure(hist_col, species=(s for s in ['O2']), floor=1e-16)
        assert len(ax_gen.patches) == 1
        assert ax_gen.patches[0].get_height() == max(float(np.max(mb.species['O2'].relative_residual)), 1e-16)
        plt.close(ax_gen.figure)

        with pytest.raises(ValueError, match='species selection is empty'):
            plot.closure(hist_col, species=(s for s in []))
        with pytest.raises(TypeError, match='species must be a name or an iterable of names'):
            plot.closure(hist_col, species=123)
        with pytest.raises(TypeError, match='species must be a name or an iterable of names'):
            plot.closure(hist_col, species=[123])
        with pytest.raises(KeyError):
            plot.closure(hist_col, species='NOPE')
        with pytest.raises(ValueError, match='generated species'):
            plot.closure(hist_col, species='pH')
    finally:
        plt.close('all')


# P13: pathways carrier weights, exact parity, monolithic Recorder, op-split error, negative, adaptive warn (M2, M3)
def test_p13_pathways_contracts(rec_mono, rec_split):
    try:
        # (a) Closed rk4 Lie model (no reconstruct), exact parity with mass_balance().reaction
        col = Column(1.0, 0.1, 0.5, 0.01, porosity=lambda z: 0.8 - 0.3 * z, ode_method='rk4')
        col.add_species('OM', init_conc=2.0, phase='solid', density=2.5, mobile=False)
        col.add_species('O2', D=1.0, init_conc=0.3, phase='aqueous', top=NoFlux(), bottom=NoFlux())
        col.add_species('DIC', D=1.0, init_conc=0.0, phase='aqueous', top=NoFlux(), bottom=NoFlux())
        col.constants.update(k=3.0, km=0.05)
        col.add_reaction('R', 'OM + O2 -> DIC', 'k * OM * O2 / (km + O2)', per='solid')
        col.solve(verbose=False)

        ax = plot.pathways(col, stacked=False)
        line_r = ax.lines[0].get_ydata()
        _, w = _monolithic.build_rate_weights(col)
        expected_p = (np.asarray(col.control_volumes) * w[0]) @ col.estimated_rates['R']
        _assert_bitwise(line_r, expected_p)

        mb = col.mass_balance()
        amount = col.dt * float(line_r[:-1].sum())
        for sp, nu in (('OM', -1.0), ('O2', -1.0), ('DIC', 1.0)):
            assert_allclose(mb[sp].reaction, nu * amount, rtol=1e-12, atol=0)
        plt.close(ax.figure)

        # (b) Nodewise capacity_s * coef_s == nu_s * w_R from effective_dcdt() and _phase_bindings
        eff = col.effective_dcdt()
        env = dict(col._phase_bindings)
        for sp, nu in (('OM', -1.0), ('O2', -1.0), ('DIC', 1.0)):
            # Evaluate coefficient of R by setting R=1 in effective_dcdt()[sp]
            coef = eval(eff[sp], {'__builtins__': {}}, {**env, 'R': 1.0})
            cap = np.broadcast_to(col._capacity(col.species[sp]), (col.N,))
            assert_allclose(cap * coef, nu * w[0], rtol=1e-15, atol=1e-15)

        # (c) Monolithic Recorder cumulative equals concat([0], cumsum(rate_amounts)) bitwise
        ax_m = plot.pathways(rec_mono, rate=False, stacked=False)
        ra = rec_mono.ledger('rate_amounts', 'r_om')
        _assert_bitwise(ax_m.lines[0].get_ydata(), np.concatenate(([0.0], np.cumsum(ra))))
        for sp, nu in (('OM', -1.0), ('O2', -1.0), ('DIC', 1.0), ('Acc', 1.0)):
            assert_allclose(rec_mono.ledger('reaction_amounts', sp), nu * ra, rtol=1e-12, atol=1e-15)
        plt.close(ax_m.figure)

        # (d) Op-split streaming Recorder raises exact message
        with pytest.raises(
            ValueError,
            match=re.escape(
                "pathways() needs depth-integrated reaction amounts, which only coupling='monolithic' "
                "steps record (StepReport.rate_amounts is empty for operator-split streaming). "
                "Use coupling='monolithic', or run the Column with streaming=False and pass the model"
            ),
        ):
            plot.pathways(rec_split)

        # (e) Negative rate with stacked=True raises
        neg_col = Column(1.0, 0.2, 0.1, 0.05, ode_method='rk4', non_negative_rates=False)
        neg_col.add_species('A', theta=1.0, D=0.0, init_conc=1.0, top=NoFlux(), bottom=NoFlux(), int_transport=False)
        neg_col.rates['Rn'] = '-A'
        neg_col.dcdt['A'] = 'Rn'
        neg_col.solve(verbose=False)
        with pytest.raises(
            ValueError,
            match=re.escape("stacked=True needs non-negative values; rate 'Rn' has negative values. Use stacked=False"),
        ):
            plot.pathways(neg_col, stacked=True)

        # (f) Unreconstructed adaptive solver emits warning
        sc = Column(1.0, 0.2, 0.1, 0.05, ode_method='scipy')
        sc.add_species('A', theta=1.0, D=0.0, init_conc=1.0, top=NoFlux(), bottom=NoFlux(), int_transport=False)
        sc.rates['R'] = '0.5 * A'
        sc.dcdt['A'] = '-R'
        sc.solve(verbose=False)
        with pytest.warns(UserWarning, match='reconstruct_rates'):
            ax_w = plot.pathways(sc, stacked=False)
        plt.close(ax_w.figure)
    finally:
        plt.close('all')


# P14: fit pre-run error, re-solve at res.x, residual sign/sigma, filtering, axes validation (M22, M23)
def test_p14_fit_contracts(fitted):
    try:
        # Before run()
        b_unfit = Batch(0.5, 0.05)
        b_unfit.add_species('A', 1.0)
        b_unfit.constants['k'] = 1.0
        b_unfit.rates['R'] = 'k * A'
        b_unfit.dcdt['A'] = '-R'
        cal_unfit = Calibrator(b_unfit)
        cal_unfit.add_parameter('k', 0.1, 5.0)
        cal_unfit.add_measurement('A', [1.0, 0.8], [0.0, 0.2])
        with pytest.raises(RuntimeError, match=re.escape('Call run() before fit()')):
            plot.fit(cal_unfit)

        # Fresh reference solve at res.x
        cal = _make_fitted_batch()
        x_opt = cal.res.x.copy()
        cal._apply_parameters(x_opt)
        cal.lab.solve(verbose=False)
        expected_a = cal.lab.species['A']['concentration'][0].copy()
        expected_b = cal.lab.species['B']['concentration'][0].copy()
        series = cal._series()
        expected_res = np.concatenate([
            (cal.lab.species[s.name]['concentration'][s.depth_index, s.sim_idx] - s.observed) / s.sigma
            for s in series
        ])

        # Perturb lab to a wrong parameter value before calling plot.fit (M23)
        cal._apply_parameters(np.array([4.5]))
        cal.lab.solve(verbose=False)

        fig, axes = plot.fit(cal, residuals=True)
        assert axes.shape == (2, 2)
        # Model lines match fresh solve at res.x bitwise
        model_a = [ln for ln in axes[0, 0].lines if ln.get_label() == 'model'][0]
        model_b = [ln for ln in axes[1, 0].lines if ln.get_label() == 'model'][0]
        _assert_bitwise(model_a.get_ydata(), expected_a)
        _assert_bitwise(model_b.get_ydata(), expected_b)

        # Series A has sigma (error bar LineCollection present); series B has no sigma
        assert len(axes[0, 0].collections) >= 1
        assert len(axes[1, 0].collections) == 0
        assert axes[0, 1].get_ylabel() == '(model - observed) / sigma'
        assert axes[1, 1].get_ylabel() == 'model - observed, mmol/L'

        # Concatenated residual points equal (out - observed) / sigma (M22)
        drawn_res = np.concatenate([axes[0, 1].lines[0].get_ydata(), axes[1, 1].lines[0].get_ydata()])
        assert_allclose(drawn_res, expected_res, rtol=1e-15, atol=1e-15)
        plt.close(fig)

        # Filtering by species and residuals=False
        fig_sub, axes_sub = plot.fit(cal, species='B', residuals=False)
        assert axes_sub.shape == (1,)
        assert axes_sub[0].get_title() == 'B'
        plt.close(fig_sub)

        # Pre-allocated axes validation
        fig_ext, ext_axes = plt.subplots(1, 2)
        fig_ret, ret_axes = plot.fit(cal, residuals=False, axes=ext_axes)
        assert fig_ret is fig_ext
        assert ret_axes.shape == (2,)
        plt.close(fig_ext)

        fig_bad, bad_ax = plt.subplots()
        with pytest.raises(ValueError, match=re.escape('axes must hold 2 Axes, got 1')):
            plot.fit(cal, residuals=False, axes=[bad_ax])
        with pytest.raises(
            ValueError,
            match=re.escape('axes must hold 2 x 2 Axes (plot, residual) for residuals=True, got 1'),
        ):
            plot.fit(cal, residuals=True, axes=[bad_ax])
        with pytest.raises(TypeError, match='ax must be a matplotlib Axes or None'):
            plot.fit(cal, residuals=False, axes=[bad_ax, 'not-an-ax'])
        plt.close(fig_bad)

        # Column two-depth titles
        col = Column(1.0, 0.25, 0.2, 0.05, ode_method='rk4', units=UNITS_COL)
        col.add_species('A', theta=1.0, D=0.0, init_conc=1.0, top=NoFlux(), bottom=NoFlux(), int_transport=False)
        col.constants['k'] = 1.0
        col.rates['R'] = 'k * A'
        col.dcdt['A'] = '-R'
        col.solve(verbose=False)
        c_cal = Calibrator(col)
        c_cal.add_parameter('k', 0.1, 5.0)
        c_cal.add_measurement('A', col.species['A']['concentration'][0, [0, 2, 4]], [0.0, 0.1, 0.2], depth=0.0)
        c_cal.add_measurement('A', col.species['A']['concentration'][2, [0, 2, 4]], [0.0, 0.1, 0.2], depth=0.5)
        c_cal.run(method='least_squares')
        fig_c, axes_c = plot.fit(c_cal, residuals=False)
        titles = [a.get_title() for a in axes_c]
        assert titles == ['A, x = 0.5 cm', 'A, x = 0 cm']
        plt.close(fig_c)
    finally:
        plt.close('all')


# P15: rcParams invariance in subprocess + style() context manager (M9)
def test_p15_rcparams_invariance_and_style():
    env = {**os.environ, 'MPLBACKEND': 'Agg', 'PYTHONPATH': str(REPO_ROOT)}
    script = """
import copy
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

before = copy.deepcopy(dict(matplotlib.rcParams))

from porousmedialab import Batch, Calibrator, Column, Fixed, NoFlux, Recorder, Reservoir, plot

assert dict(matplotlib.rcParams) == before

col = Column(1.0, 0.2, 0.1, 0.02, ode_method='rk4', units={'length': 'cm', 'time': 'yr', 'concentration': 'mmol/L'})
col.add_species('O2', theta=1.0, D=1.0, init_conc=0.3, top=Fixed(0.3), bottom=NoFlux())
col.constants['k'] = 0.5
col.rates['R'] = 'k * O2'
col.dcdt['O2'] = '-R'
col.solve(verbose=False)

scol = Column(1.0, 0.2, 0.1, 0.02, ode_method='batched_stiff', streaming=True, coupling='monolithic',
              reaction_backend='numpy', units={'length': 'cm', 'time': 'yr', 'concentration': 'mmol/L'})
scol.add_species('O2', theta=1.0, D=1.0, init_conc=0.3, top=Reservoir(5.0, conc=0.3, source=0.0), bottom=NoFlux())
scol.constants['k'] = 0.5
scol.rates['R'] = 'k * O2'
scol.dcdt['O2'] = '-R'
rec = Recorder(scol)
for _ in range(3):
    rec.append(scol.step(0.02))

b = Batch(0.2, 0.05, ode_method='rk4')
b.add_species('A', 1.0)
b.constants['k'] = 1.0
b.rates['R'] = 'k * A'
b.dcdt['A'] = '-R'
b.solve(verbose=False)
cal = Calibrator(b)
cal.add_parameter('k', 0.1, 5.0)
cal.add_measurement('A', b.species['A']['concentration'][0, [0, 2, 4]], [0.0, 0.1, 0.2])
cal.run(method='least_squares')

plot.time_depth(col, 'O2')
plot.profiles(col, 'O2')
plot.timeseries(col, 'O2')
plot.panel(col, ['O2'])
plot.boundary_fluxes(col, 'O2')
plot.budget(rec, 'O2')
plot.closure(col)
plot.pathways(col)
plot.fit(cal)
plt.close('all')

assert dict(matplotlib.rcParams) == before

with plot.style('paper'):
    assert matplotlib.rcParams['font.size'] == 8
assert dict(matplotlib.rcParams) == before

with plot.style('talk'):
    assert matplotlib.rcParams['font.size'] == 14
assert dict(matplotlib.rcParams) == before
"""
    subprocess.run([sys.executable, '-c', script], check=True, cwd=REPO_ROOT, env=env)

    # Validation happens at call time (not at __enter__)
    with pytest.raises(ValueError, match=re.escape("Unknown style 'nope'. Available: paper, talk")):
        plot.style('nope')


# P16: Parametrized error table covering section 2 contracts
def test_p16_error_table(hist_col, hist_batch1, rec_split, rec_mono, fitted):
    stream_col = _make_hist_col(streaming=True, units=UNITS_COL)
    empty_rec = Recorder(stream_col)
    base_lab = object.__new__(Lab)

    col_exp = 'a Column or a Recorder of a Column'
    stream_msg = 'needs stored results, but this model has streaming=True.'
    cnt_msg = 'contours must be None, a positive integer or a sequence of levels'
    cases = [
        (lambda: plot.time_depth(123, 'O2'), TypeError, f'plot.time_depth() expects {col_exp}, got int'),
        (lambda: plot.time_depth(base_lab, 'O2'), TypeError, f'plot.time_depth() expects {col_exp}, got Lab'),
        (lambda: plot.time_depth(hist_batch1, 'A'), ValueError, 'plot.time_depth() needs a Column, got a Batch'),
        (lambda: plot.time_depth(stream_col, 'O2'), RuntimeError, f'plot.time_depth() {stream_msg}'),
        (lambda: plot.time_depth(hist_col, 42), TypeError, 'species must be a name, got 42'),
        (lambda: plot.time_depth(hist_col, 'NOPE'), ValueError, "Unknown species 'NOPE'. Available:"),
        (lambda: plot.time_depth(hist_col, 'O2', ax='bad'), TypeError, 'ax must be a matplotlib Axes or None, got str'),
        (lambda: plot.time_depth(hist_col, 'O2', robust=1), ValueError, 'robust must be True or False, got 1'),
        (lambda: plot.time_depth(hist_col, 'O2', symmetric='yes'), ValueError,
         "symmetric must be True or False, got 'yes'"),
        (lambda: plot.time_depth(hist_col, 'O2', colorbar=0), ValueError, 'colorbar must be True or False, got 0'),
        (lambda: plot.time_depth(hist_col, 'O2', contours=0), ValueError, cnt_msg),
        (lambda: plot.time_depth(hist_col, 'O2', contours=True), ValueError, cnt_msg),
        (lambda: plot.timeseries(stream_col, 'O2'), RuntimeError, f'plot.timeseries() {stream_msg}'),
        (lambda: plot.panel(hist_col, kind='bad'), ValueError,
         "kind must be 'profiles', 'time_depth' or 'timeseries', got 'bad'"),
        (lambda: plot.panel(hist_col, ncols=0), ValueError, 'ncols must be a positive integer, got 0'),
        (lambda: plot.panel(hist_col, ncols=True), ValueError, 'ncols must be a positive integer, got True'),
        (lambda: plot.panel(hist_col, species=[]), ValueError, 'species selection is empty'),
        (lambda: plot.panel(hist_col, species=123), TypeError,
         'species must be a name or an iterable of names, got 123'),
        (lambda: plot.panel(hist_col, species=['O2', 5]), TypeError,
         'species must be a name or an iterable of names, got 5'),
        (lambda: plot.boundary_fluxes(stream_col, 'O2'), RuntimeError, f'plot.boundary_fluxes() {stream_msg}'),
        (lambda: plot.boundary_fluxes(empty_rec, 'O2'), ValueError,
         'boundary_fluxes() needs at least one recorded step'),
        (lambda: plot.boundary_fluxes(hist_col, 'HCO3'), ValueError, "Unknown species 'HCO3'. Available:"),
        (lambda: plot.boundary_fluxes(hist_col, 'O2', include_nonlocal=1), ValueError,
         'include_nonlocal must be True or False, got 1'),
        (lambda: plot.boundary_fluxes(hist_col, 'O2', rate='yes'), ValueError,
         "rate must be True or False, got 'yes'"),
        (lambda: plot.budget(rec_mono, 'O2', scope='bad'), ValueError,
         "scope must be 'sediment', 'reservoir' or 'combined'"),
        (lambda: plot.budget(rec_mono, 'O2', cell=1), ValueError, 'cell applies to a Batch'),
        (lambda: plot.budget(empty_rec, 'O2'), ValueError, 'budget() needs at least one recorded step'),
        (lambda: plot.budget(rec_split, 'O2', scope='reservoir'), ValueError,
         "scope='reservoir' requires a Column with a Reservoir top boundary"),
        (lambda: plot.budget(rec_mono, 'OM', scope='reservoir'), ValueError,
         "Species 'OM' has no Reservoir in any recorded step"),
        (lambda: plot.closure(123), TypeError,
         'plot.closure() expects a Batch, Column, Recorder or MassBalance, got int'),
        (lambda: plot.closure(empty_rec), ValueError, 'closure() needs at least one recorded step'),
        (lambda: plot.pathways(hist_batch1), ValueError, 'plot.pathways() needs a Column, got a Batch'),
        (lambda: plot.pathways(stream_col), RuntimeError, f'plot.pathways() {stream_msg}'),
        (lambda: plot.pathways(empty_rec), ValueError, 'pathways() needs at least one recorded step'),
        (lambda: plot.pathways(hist_col, reactions='NOPE'), ValueError, "Unknown rate 'NOPE'. Available: R"),
        (lambda: plot.pathways(hist_col, reactions=[]), ValueError, 'reactions selection is empty'),
        (lambda: plot.pathways(hist_col, stacked=1), ValueError, 'stacked must be True or False, got 1'),
        (lambda: plot.fit(hist_col), TypeError, 'plot.fit() expects a Calibrator, got Column'),
        (lambda: plot.fit(fitted, species='NOPE'), ValueError, "No measurement for 'NOPE'. Measured: A, B"),
        (lambda: plot.fit(fitted, residuals=1), ValueError, 'residuals must be True or False, got 1'),
    ]
    for fn, exc_type, fragment in cases:
        with pytest.raises(exc_type, match=re.escape(fragment)):
            fn()

    # Empty rates model
    col_norate = Column(1.0, 0.2, 0.1, 0.05)
    col_norate.add_species('C', theta=1.0, D=0.0, init_conc=1.0, top=NoFlux(), bottom=NoFlux(), int_transport=False)
    col_norate.solve(verbose=False)
    with pytest.raises(ValueError, match=re.escape('The model has no rates to plot')):
        plot.pathways(col_norate)
