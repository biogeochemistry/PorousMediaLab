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
