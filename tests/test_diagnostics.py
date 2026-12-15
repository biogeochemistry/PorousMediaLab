"""Tests for scalar and NumPy mass-balance flux totals."""

import itertools
import math
import random
import struct

import numpy as np

from porousmedialab import diagnostics


def _bits(values):
    return tuple(struct.pack('<d', x) for x in values)


def test_scalar_flux_totals_bitwise_equal_numpy():
    # Verify the import-time zero tables match the installed NumPy on this platform.
    assert _bits(diagnostics._ZERO_SINGLE) == _bits((float(np.sum(0.0)), float(np.sum(-0.0))))
    for (a_cls, b_cls, kind), value in diagnostics._ZERO_SIDES.items():
        a_val = {'p': 0.0, 'n': -0.0, 'x': -1.0}[a_cls]
        b_val = {'p': 0.0, 'n': -0.0, 'x': -1.0}[b_cls]
        if kind == 'in':
            pair = np.asarray([-a_val, -b_val])
            expected = float(np.maximum(-pair, 0).sum())
        else:
            pair = np.asarray([a_val, b_val])
            expected = float(np.maximum(pair, 0).sum())
        assert struct.pack('<d', value) == struct.pack('<d', expected), (a_cls, b_cls, kind)

    special = [
        0.0, -0.0,
        5e-324, -5e-324,
        2.2250738585072014e-308, -2.2250738585072014e-308,
        1e-300, -1e-300,
        0.1, -0.1, 1.0, -1.0, 3.0, -3.0,
        1.7976931348623157e308, -1.7976931348623157e308,
    ]
    with np.errstate(over='ignore'):
        for top, bottom in itertools.product(special, repeat=2):
            for exchange in (0.0, -0.0, top, 7.5e-310):
                actual = diagnostics._flux_totals(top, bottom, exchange)
                expected = diagnostics._flux_totals_numpy(top, bottom, exchange)
                assert _bits(actual) == _bits(expected), (top, bottom, exchange, actual, expected)

    rng = random.Random(145)
    for _ in range(2500):
        top = rng.uniform(-1, 1) * 10.0 ** rng.randint(-320, 300)
        bottom = rng.uniform(-1, 1) * 10.0 ** rng.randint(-320, 300)
        exchange = rng.uniform(-1, 1) * 10.0 ** rng.randint(-320, 300)
        actual = diagnostics._flux_totals(top, bottom, exchange)
        expected = diagnostics._flux_totals_numpy(top, bottom, exchange)
        assert _bits(actual) == _bits(expected), (top, bottom, exchange)

    # Non-finite floats and non-float inputs must delegate to the NumPy path bitwise.
    non_finite = (float('nan'), float('inf'), float('-inf'))
    for bad in non_finite:
        for triple in ((bad, 0.0, 0.0), (0.0, bad, 0.0), (0.0, 0.0, bad), (bad, -0.0, 1.0)):
            actual = diagnostics._flux_totals(*triple)
            expected = diagnostics._flux_totals_numpy(*triple)
            assert _bits(actual) == _bits(expected), (triple, actual, expected)
            if math.isnan(bad):
                assert any(math.isnan(v) for v in actual)

    for triple in (
        (1, -2, 0),
        (np.float64(-0.0), np.float64(0.0), np.float64(-0.0)),
        (np.array([1.0, -0.5]), np.array([-0.25, 0.75]), np.array([0.1, -0.1])),
    ):
        actual = diagnostics._flux_totals(*triple)
        expected = diagnostics._flux_totals_numpy(*triple)
        assert _bits(actual) == _bits(expected), (triple, actual, expected)


def _assert_bitwise_array(actual, expected):
    actual = np.asarray(actual, dtype=np.float64)
    expected = np.asarray(expected, dtype=np.float64)
    assert actual.shape == expected.shape
    assert actual.tobytes() == expected.tobytes()


def test_mass_balance_to_dataframe_column():
    from porousmedialab import Column

    units = dict(length='cm', time='yr', concentration='mmol/L')
    col = Column(10, 0.5, 0.2, 0.01, ode_method='rk4', units=units)
    col.add_species(0.8, 'O2', 1.0, 0.2, 0.25, 'dirichlet', 0.0, 'flux')
    col.add_species(0.2, 'OM', 1e-18, 1.0, 0.0, 'flux', 0.0, 'flux')
    col.constants['k'] = 1.0
    col.rates['R'] = 'k*OM*O2'
    col.dcdt.update(O2='-R', OM='-R')
    col.solve(verbose=False)

    mb = col.mass_balance()
    frame = mb.to_dataframe()
    expected_cols = [
        'species', 'start', 'end', 'top_flux', 'bottom_flux', 'boundary_in',
        'boundary_out', 'nonlocal_', 'reaction', 'clamp', 'henry', 'acid_base',
        'residual', 'scale', 'relative_residual', 'unit',
    ]
    assert list(frame.columns) == expected_cols
    assert list(frame['species']) == ['O2', 'OM']
    assert list(frame['unit']) == ['cm*mmol/L', 'cm*mmol/L']
    for row_idx, name in enumerate(['O2', 'OM']):
        bal = mb[name]
        for field in expected_cols[1:-1]:
            assert frame[field].dtype == np.float64
            _assert_bitwise_array(frame.loc[row_idx, field], getattr(bal, field))
    assert frame.attrs == {
        't_start': mb.t_start,
        't_end': mb.t_end,
        'steps': mb.steps,
        'units': mb.units,
        'time_unit': 'yr',
    }


def test_mass_balance_to_dataframe_batch_single_and_multi_cell():
    from porousmedialab import Batch

    b1 = Batch(0.5, 0.1, ode_method='rk4', N=1)
    b1.add_species('A', 1.0)
    b1.add_species('B', 0.0)
    b1.constants['k'] = 1.0
    b1.rates['R'] = 'k*A'
    b1.dcdt.update(A='-R', B='R')
    b1.solve(verbose=False)

    mb1 = b1.mass_balance()
    f1 = mb1.to_dataframe()
    assert 'cell' not in f1.columns
    assert list(f1['species']) == ['A', 'B']
    assert all(val is None for val in f1['unit'])
    for row_idx, name in enumerate(['A', 'B']):
        _assert_bitwise_array(f1.loc[row_idx, 'start'], mb1[name].start[0])
        _assert_bitwise_array(f1.loc[row_idx, 'relative_residual'], mb1[name].relative_residual[0])

    b3 = Batch(0.5, 0.1, ode_method='rk4', N=3, units=dict(time='d', concentration='umol/L'))
    b3.add_species('A', np.array([1.0, 2.0, 3.0]))
    b3.add_species('B', 0.0)
    b3.constants['k'] = 1.0
    b3.rates['R'] = 'k*A'
    b3.dcdt.update(A='-R', B='R')
    b3.solve(verbose=False)

    mb3 = b3.mass_balance()
    f3 = mb3.to_dataframe()
    assert list(f3.columns[:3]) == ['species', 'cell', 'start']
    assert f3['cell'].dtype == np.int64
    assert list(f3['species']) == ['A', 'A', 'A', 'B', 'B', 'B']
    assert list(f3['cell']) == [0, 1, 2, 0, 1, 2]
    assert list(f3['unit']) == ['umol/L'] * 6
    for name in ('A', 'B'):
        sub = f3.loc[f3['species'] == name]
        bal = mb3[name]
        for field in ('start', 'end', 'reaction', 'clamp', 'henry', 'acid_base',
                      'residual', 'scale', 'relative_residual'):
            _assert_bitwise_array(sub[field].to_numpy(), getattr(bal, field))
        for field in ('top_flux', 'bottom_flux', 'boundary_in', 'boundary_out', 'nonlocal_'):
            _assert_bitwise_array(sub[field].to_numpy(), np.full(3, getattr(bal, field)))


def test_mass_balance_to_dataframe_empty():
    mb = diagnostics.MassBalance(0.0, 1.0, 0, 'concentration', {}, unit=None, time_unit=None)
    frame = mb.to_dataframe()
    assert frame.empty
    assert 'cell' not in frame.columns
    assert list(frame.columns) == [
        'species', 'start', 'end', 'top_flux', 'bottom_flux', 'boundary_in',
        'boundary_out', 'nonlocal_', 'reaction', 'clamp', 'henry', 'acid_base',
        'residual', 'scale', 'relative_residual', 'unit',
    ]
    assert frame.attrs == {
        't_start': 0.0, 't_end': 1.0, 'steps': 0, 'units': 'concentration', 'time_unit': None,
    }


def test_numerical_check_to_dataframe_dtypes_and_attrs():
    import pandas as pd

    items = (
        diagnostics.CheckItem('O2', 'peclet', 0.4, 2.0, 'accuracy', True, 2.5, None, node=3, note='ok'),
        diagnostics.CheckItem(None, 'reaction_step', 1.2, 2.78, 'stability', None, None, 0.05, node=None, note=''),
        diagnostics.CheckItem('OM', 'courant', 3.0, 1.0, 'stability', False, 0.2, 0.01, node=0, note='high'),
    )
    nc = diagnostics.NumericalCheck(
        dt=0.01, dx=0.5, items=items, dx_max=0.2, dt_max=0.01,
        unused_rates=('R_unused',), unused_constants=('c_unused',),
        length_unit='cm', time_unit='yr', spacing_range=(0.2, 0.8),
    )
    frame = nc.to_dataframe()
    assert list(frame.columns) == [
        'species', 'quantity', 'value', 'limit', 'kind', 'ok', 'dx_max', 'dt_max', 'node', 'note',
    ]
    assert frame['species'].dtype == object
    assert frame['quantity'].dtype == object
    assert frame['value'].dtype == np.float64
    assert frame['limit'].dtype == np.float64
    assert frame['kind'].dtype == object
    assert frame['ok'].dtype == pd.BooleanDtype()
    assert frame['dx_max'].dtype == np.float64
    assert frame['dt_max'].dtype == np.float64
    assert frame['node'].dtype == pd.Int64Dtype()
    assert frame['note'].dtype == object

    assert frame.loc[0, 'species'] == 'O2'
    assert frame.loc[1, 'species'] is None
    assert bool(frame.loc[0, 'ok']) is True
    assert pd.isna(frame.loc[1, 'ok'])
    assert bool(frame.loc[2, 'ok']) is False
    assert np.isnan(frame.loc[0, 'dt_max'])
    assert np.isnan(frame.loc[1, 'dx_max'])
    assert frame.loc[0, 'node'] == 3
    assert pd.isna(frame.loc[1, 'node'])
    assert frame.loc[2, 'node'] == 0
    assert frame.attrs == {
        'dt': 0.01,
        'dx': 0.5,
        'dx_max': 0.2,
        'dt_max': 0.01,
        'length_unit': 'cm',
        'time_unit': 'yr',
        'spacing_range': (0.2, 0.8),
        'unused_rates': ('R_unused',),
        'unused_constants': ('c_unused',),
    }


def test_diagnostics_to_dataframe_missing_pandas(monkeypatch):
    import re
    import sys
    import pytest

    monkeypatch.setitem(sys.modules, 'pandas', None)
    mb = diagnostics.MassBalance(0.0, 0.0, 0, 'concentration', {})
    msg_mb = "MassBalance.to_dataframe() requires the optional package 'pandas'. Install it with: pip install pandas"
    with pytest.raises(ImportError, match=f'^{re.escape(msg_mb)}$'):
        mb.to_dataframe()

    nc = diagnostics.NumericalCheck(dt=0.1, dx=None, items=(), dx_max=math.inf, dt_max=math.inf)
    msg_nc = (
        "NumericalCheck.to_dataframe() requires the optional package 'pandas'. "
        "Install it with: pip install pandas"
    )
    with pytest.raises(ImportError, match=f'^{re.escape(msg_nc)}$'):
        nc.to_dataframe()
