"""Contracts for model checks, stability warnings and discrete run balances."""

from collections.abc import Mapping
from dataclasses import fields
from enum import Enum
from itertools import product
from math import factorial
import pickle
import re
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest
from scipy.sparse import issparse
from scipy.sparse.linalg import SuperLU

import porousmedialab as pml
from porousmedialab import Batch, Column, ExpressionError, NumericalCheck, NumericalInstabilityError
from porousmedialab import NumericalStabilityWarning, ReactionStepWarning, TransportStabilityWarning
from porousmedialab import desolver, lab
from porousmedialab.diagnostics import SpeciesBalance, stability_function
from tests.test_column_water_flow import _add, _column, _synthetic
from tests.test_streaming_step import add_carbonate, assert_bits


@pytest.mark.parametrize('dx, w, diffusion, peclet, dx_max',
                         [(1, 50, .1, 500, .004), (.5, 20, 1, 10, .1)])
@pytest.mark.parametrize('advection', ['central', 'auto', 'upwind'])
def test_t1_column_peclet(dx, w, diffusion, peclet, dx_max, advection, capsys):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model = Column(10, dx, 1, .01, w=w, advection=advection)
        model.add_species(.8, 'C', diffusion, 0, 1, 'dirichlet', 0, 'flux')
        report = model.check()
        model.solve(verbose=False)
    item = next(item for item in report.items if item.quantity == 'peclet')
    assert item.value == pytest.approx(peclet, rel=1e-12)
    assert item.limit == 2 and item.ok is False
    assert item.dx_max == pytest.approx(dx_max, rel=1e-12)
    assert repr(report) == str(report)
    assert 'cell Peclet' in str(report)
    assert capsys.readouterr().out == ''
    if advection == 'central':
        warning, = caught
        assert warning.category is TransportStabilityWarning
        assert f'{peclet} (> 2)' in str(warning.message)
        assert str(warning.message).endswith(
            f"Suggested dx <= {dx_max:g} (current dx = {dx:g}), or advection='auto'.")
        assert item.kind == 'stability' and report.ok is False
        assert report.dx_max == pytest.approx(dx_max, rel=1e-12)
        assert report.summary() == f'1 stability limit violated: C cell Peclet {peclet} > 2 (dx <= {dx_max:g})'
    else:
        assert not caught
        assert item.kind == 'accuracy' and report.ok and np.isinf(report.dx_max)
        assert 'advice' in str(report)
        assert model.C.concentration.max() == pytest.approx(1, abs=1e-14)


@pytest.mark.parametrize('dt', [0, -1, np.inf, np.nan, True, '0.1'])
def test_check_rejects_invalid_step_width(dt):
    with pytest.raises(ValueError, match='^dt must be a positive finite number$'):
        Batch(1, .1).check(dt=dt)


def _decay(model, k=1000):
    model.constants['k'] = k
    model.rates['R'] = 'k*A'
    model.dcdt['A'] = '-R'
    return model


def _decaying_batch(method='rk4', *, k=1000, N=1, tend=1, **options):
    model = Batch(tend, .1, method, N=N, **options)
    model.add_species('A', 1.)
    return _decay(model, k)


@pytest.mark.parametrize('method, real_limit, imaginary_limit', [
    ('rk4', 2.785293563405945, 2.828427125),
    ('butcher5', 3.386493127, .852312022),
])
def test_t3_reaction_stability_region(method, real_limit, imaginary_limit):
    model = _decaying_batch(method, non_negative_rates=False)
    item, = model.check().items
    assert (item.quantity, item.species, item.node, item.ok) == ('reaction_step', 'A', 0, False)
    assert item.value == pytest.approx(100, rel=1e-6)
    assert item.limit == pytest.approx(real_limit, rel=1e-9)
    assert item.dt_max == pytest.approx(real_limit / 1000, rel=1e-6)
    model.add_species('B', 1.)
    model.dcdt.update(A='-k*B', B='k*A')
    report = model.check(dt=.001)
    assert report.dt_max == pytest.approx(imaginary_limit / 1000, rel=1e-6)
    assert report.ok is (method == 'rk4')
    model.dcdt.update(A='k*A', B='0')
    assert model.check().ok and np.isinf(model.check().dt_max)

    z = np.array([-.8, -2.2j, -1.3 + .7j, 1 + .2j])
    degree = 4 if method == 'rk4' else 5
    expected = sum(z**i / factorial(i) for i in range(degree + 1))
    if method == 'butcher5':
        expected += z**6 / 640
    assert_allclose(stability_function(method, z), expected, atol=1e-14, rtol=0)


@pytest.mark.parametrize('method', ['rk4', 'scipy', 'scipy_sequential', 'batched_stiff'])
def test_t3_reaction_method_and_strang_width(method):
    model = Column(1, .25, 1, .1, ode_method=method, splitting='strang')
    model.add_species(.8, 'A', 0, 1., None, None, None, None, int_transport=False)
    _decay(model)
    if method == 'rk4':
        item, = model.check().items
        assert item.value == pytest.approx(50, rel=1e-6)
        assert item.dt_max == pytest.approx(2 * 2.785293563405945 / 1000, rel=1e-6)
    else:
        assert not model.check().items


def test_t3_reaction_check_uses_worst_batch_node():
    model = _decaying_batch(N=3)
    model.set_constants(k=np.array([1., 8., 4.]))
    item, = model.check().items
    assert item.node == 1
    assert item.value == pytest.approx(.8)


def test_t4_solve_warns_once_and_obeys_warning_filters():
    model = _decaying_batch()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)
        model.solve(verbose=False)
        _decaying_batch(k=1).solve(verbose=False)
    assert [entry.category for entry in caught] == [ReactionStepWarning] * 3
    assert all(entry.filename == __file__ for entry in caught)
    assert 'Use dt <= 0.002785' in str(caught[0].message)
    assert "'A' ran out in a reaction step of 'rk4'" in str(caught[1].message)
    assert 'Use dt <= 0.002785' in str(caught[2].message)
    model = _decaying_batch()
    with warnings.catch_warnings():
        warnings.simplefilter('error', ReactionStepWarning)
        with pytest.raises(ReactionStepWarning):
            model.solve(verbose=False)
    assert not model.A.concentration[:, 1:].any()
    assert model.mass_balance().steps == 0
    assert issubclass(TransportStabilityWarning, NumericalStabilityWarning)
    assert issubclass(NumericalStabilityWarning, UserWarning)


def test_check_handles_evaluation_errors_without_changing_filters():
    model = _decaying_batch()
    model.dcdt['A'] = '-A[0]'
    with warnings.catch_warnings(record=True) as caught, np.errstate(all='raise'):
        warnings.simplefilter('error')
        filters = warnings.filters.copy()
        item, = model.check().items
        assert not caught and warnings.filters == filters
        assert set(np.geterr().values()) == {'raise'}
    assert item.ok is None and np.isnan(item.value)
    assert 'ValueError' in item.note and 'A[0]' in item.note
    assert 'n/a' in repr(model.check())


def test_check_reports_unknown_names_without_changing_filters():
    model = _decaying_batch()
    model.dcdt['A'] = 'missing_constant*A'
    with warnings.catch_warnings(record=True) as caught, np.errstate(all='raise'):
        warnings.simplefilter('error')
        filters = warnings.filters.copy()
        with pytest.raises(ExpressionError, match=re.escape(
                "dcdt['A'] = 'missing_constant*A': unknown name 'missing_constant' at column 1.")):
            model.check()
        assert not caught and warnings.filters == filters
        assert set(np.geterr().values()) == {'raise'}


def _closed_column(**options):
    model = Column(2, .1, .4, .05, **options)
    model.add_species(.6 + .3 * np.exp(-model.x), 'A', .05, 1 + np.sin(3 * model.x),
                      0, 'flux', 0, 'flux')
    return model


def _reacting_column(method, splitting, policy='clip', kind='dirichlet', *, streaming=False):
    model = Column(1, .05, .24, .02, w=.2, ode_method=method,
                   splitting=splitting, negative_policy=policy, streaming=streaming)
    for name, initial, top in [('A', .5, 1.), ('B', .01, .05), ('O', .3, .3)]:
        model.add_species(.8, name, .02, initial, top, kind, .001, 'flux')
    model.constants['k'] = 3.
    model.rates['R'] = 'k*A*O'
    model.dcdt.update(A='-R', B='R', O='-0.5*R')
    return model


def _henry_column():
    model = _closed_column(ode_method='rk4')
    model.add_species(.2, 'G', .05, 0., 0, 'flux', 0, 'flux')
    model.add_partition_equilibrium('A', 'G', .8)
    return _decay(model, .5)


def _acid_base_column():
    model = _closed_column(ode_method='rk4')
    add_carbonate(model, henry=False)
    return model


def _exchange_column():
    model = _closed_column()
    model.add_nonlocal_exchange('A', 3., c0=.25)
    return model


def _edited_boundary_column():
    model = _closed_column()
    model.A.bc_top_type = 'dirichlet'
    return model


def _fingerprint(value, seen=None):
    if seen is None:
        seen = set()
    if isinstance(value, np.ndarray):
        return value.dtype.str, value.shape, value.strides, value.tobytes()
    if isinstance(value, (str, bytes, int, float, complex, Enum, np.generic, type(None))):
        return repr(value)
    identity = id(value)
    if identity in seen:
        return type(value), identity
    return type(value), identity, _fingerprint_contents(value, seen | {identity})


def _fingerprint_contents(value, seen):
    if isinstance(value, SuperLU):
        return tuple(_fingerprint(x, seen)[-1] for x in (value.perm_r, value.perm_c, value.L, value.U))
    if issparse(value):
        return value.format, value.shape, tuple(a.tobytes() for a in (value.data, value.indices, value.indptr))
    if isinstance(value, Mapping):
        return tuple((key, _fingerprint(entry, seen)) for key, entry in value.items())
    if isinstance(value, (tuple, list)):
        return tuple(_fingerprint(entry, seen) for entry in value)
    if hasattr(value, '__dict__'):
        return _fingerprint(value.__dict__, seen)
    return repr(value)


@pytest.mark.parametrize('make', [
    _closed_column, lambda: _reacting_column('rk4', 'strang'), _henry_column,
    _acid_base_column, _exchange_column, _edited_boundary_column, lambda: _decaying_batch(N=3, k=2),
    lambda: _reacting_column('rk4', 'strang', streaming=True),
])
def test_t5_check_is_structurally_pure(make):
    model = make()
    dt = model.dt
    for _ in range(2 if model.streaming else 1):
        before = _fingerprint(model)
        assert model.check().dt == dt
        assert model.check(dt=dt / 3).dt == dt / 3
        assert _fingerprint(model) == before
        if model.streaming:
            model.step(dt)


def _histories(model):
    return ({name: (species.concentration, species.rates, species['_boundary_history'])
             for name, species in model.species.items()}, model.estimated_rates)


@pytest.mark.parametrize('method, splitting', tuple(product(('rk4', 'scipy', 'batched_stiff'), ('lie', 'strang'))))
def test_t5_solve_bit_identity_with_and_without_check(method, splitting, monkeypatch):
    checked = _reacting_column(method, splitting)
    checked.solve(verbose=False)
    monkeypatch.setattr(Column, '_solve_check',
                        lambda self: NumericalCheck(self.dt, self.dx, (), np.inf, np.inf))
    unchecked = _reacting_column(method, splitting)
    unchecked.solve(verbose=False)
    assert_bits(_histories(checked), _histories(unchecked))


@pytest.mark.parametrize('lam, advection', [(.5, 'central'), (1., 'upwind')])
def test_t6_closed_variable_capacity(lam, advection):
    model = _closed_column(time_weight=lam, advection=advection)
    model.solve(verbose=False)
    report = model.mass_balance()
    assert report.closes(rtol=1e-14)
    row = report['A']
    assert row.reaction == row.clamp == row.henry == 0
    assert row.boundary_in + row.boundary_out <= 1e-14 * row.scale


@pytest.mark.parametrize('kind, splitting, method, policy', tuple(product(
    ('dirichlet', 'flux', 'danckwerts'), ('lie', 'strang'),
    ('rk4', 'scipy', 'batched_stiff'), ('clip', 'allow'),
)))
def test_t6_reacting_open_column(kind, splitting, method, policy):
    model = _reacting_column(method, splitting, policy, kind)
    model.solve(verbose=False)
    report = model.mass_balance()
    assert report.closes()
    assert report['A'].reaction < 0 < report['B'].reaction
    assert report['A'].boundary_in > 0
    for row in report.species.values():
        assert row.boundary_out - row.boundary_in == pytest.approx(row.top_flux + row.bottom_flux, abs=1e-14)


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
@pytest.mark.filterwarnings('ignore::porousmedialab.ReactionStepWarning')
def test_t6_clipping_contributes_positive_mass(splitting):
    model = _reacting_column('rk4', splitting)
    model.set_constants(k=400.)
    model.solve(verbose=False)
    balance = model.mass_balance()
    assert model.clamp_count.total > 0
    assert any(row.clamp > 0 for row in balance.species.values())
    assert balance.closes()


def test_t6_column_henry_and_nonlocal_exchange():
    model = _henry_column()
    model.solve(verbose=False)
    report = model.mass_balance()
    assert report.closes()
    assert report['G'].henry > 0
    assert report['A'].henry == pytest.approx(-report['G'].henry, abs=1e-14)

    exchange = _exchange_column()
    exchange.solve(verbose=False)
    report = exchange.mass_balance()
    assert report.closes()
    assert report['A'].nonlocal_ > 0
    assert report['A'].nonlocal_ == pytest.approx(exchange.nonlocal_exchange('A').sum(), rel=1e-15)


@pytest.mark.parametrize('lam', [.5, 1.])
def test_exchange_check_respects_species_time_weight(lam):
    model = _closed_column(time_weight=lam)
    model.add_nonlocal_exchange('A', 3., c0=.25)
    report = model.check(dt=1)
    item = next(item for item in report.items if item.quantity == 'exchange_number')
    assert item.value == 3 and item.kind == 'stability'
    if lam == .5:
        assert item.limit == 2 and item.ok is False
        assert report.dt_max == pytest.approx(2 / 3)
    else:
        assert item.limit == np.inf and item.ok
        assert item.dt_max is None and report.dt_max == np.inf


@pytest.mark.parametrize('N, method', tuple(product((1, 3), ('rk4', 'scipy', 'batched_stiff'))))
def test_t6_batch_balance_per_cell_with_henry(N, method):
    model = _decaying_batch(method, N=N, k=2)
    model.add_species('G', 0.)
    model.add_partition_equilibrium('A', 'G', .8, gas_water_ratio=.5)
    model.solve(verbose=False)
    report = model.mass_balance()
    assert report.units == 'concentration'
    assert report.closes()
    assert report['A'].start.shape == (N,)
    assert np.all(report['G'].henry > 0)
    assert_allclose(report['A'].henry, -.5 * report['G'].henry, rtol=1e-14, atol=0)
    assert_bits(report['A'].end, model.A.concentration[:, -1])
    assert report['A'].top_flux == report['G'].bottom_flux == 0.
    assert report['A'].end.flags.writeable is False
    with pytest.raises(TypeError):
        report.species['A'] = report['G']


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
def test_t6_water_flow_uses_storage_at_each_stage(splitting):
    model = _column(9, steps=16, splitting=splitting)
    _add(model, initial=1 + model.x, kinds=('dirichlet', 'neumann'), values=(1.2, 0.))
    model.set_water_flow(_synthetic(model), species='A')
    _decay(model, .7)
    item = next(item for item in model.check().items if item.quantity == 'water_flow')
    assert item.kind == 'stability' and item.ok is True
    assert np.isnan(item.value) and np.isnan(item.limit)
    model.solve(verbose=False)
    report = model.mass_balance()
    assert report['A'].reaction < 0
    assert report.closes(rtol=1e-13)


@pytest.mark.parametrize('method, splitting', [('rk4', 'lie'), ('batched_stiff', 'strang')])
def test_t6_streaming_matches_step_reports_and_history(method, splitting):
    options = dict(method=method, splitting=splitting)
    stream = _reacting_column(**options, streaming=True)
    history = _reacting_column(**options)
    for model in (stream, history):
        model.add_nonlocal_exchange('A', 3., c0=.25)
    reports = [stream.step(stream.dt) for _ in range(len(history.time) - 1)]
    history.solve(verbose=False)
    balance = stream.mass_balance(['B', 'A'])
    assert tuple(balance.species) == ('A', 'B')
    assert balance.steps == len(reports) and balance.t_start == reports[0].t0
    assert balance.t_end == reports[-1].t1 and balance.closes()
    assert repr(balance) == str(balance) and 'max relative residual' in str(balance)
    reference = history.mass_balance()
    for name, row in balance.species.items():
        assert_bits(row.start, reports[0].inventory_start[name])
        assert_bits(row.end, reports[-1].inventory_end[name])
        for term in ('top_flux', 'bottom_flux', 'nonlocal_', 'reaction', 'clamp', 'henry', 'acid_base'):
            field = f'{term}_amounts' if term in ('reaction', 'clamp', 'henry', 'acid_base') else term
            assert getattr(row, term) == pytest.approx(
                sum(getattr(step, field)[name] for step in reports), rel=1e-15, abs=0)
        _assert_balance_fields_close(row, reference[name])


def _assert_balance_fields_close(actual, expected):
    for field in fields(SpeciesBalance):
        if field.name not in ('species', 'residual'):
            assert_allclose(getattr(actual, field.name), getattr(expected, field.name),
                            rtol=1e-14, atol=1e-16, err_msg=field.name)


def test_t8_history_balance_lifecycle(monkeypatch):
    model = _reacting_column('rk4', 'lie')
    assert model.mass_balance().steps == 0
    assert model.mass_balance()['A'].residual == 0
    original = model._operators

    def fail_after_operators(i, first):
        original(i, first)
        if i == 3:
            raise FloatingPointError('injected after reaction')

    with monkeypatch.context() as patch:
        patch.setattr(model, '_operators', fail_after_operators)
        with pytest.raises(NumericalInstabilityError) as error:
            model.solve(verbose=False)
    report = model.mass_balance()
    assert report.steps == 2 and report.t_end == model.time[2] and report.closes()
    assert error.value.time_index == 3 and error.value.x == model.x[error.value.node]
    model.reset()
    assert model.mass_balance().steps == 0
    model.integrate_one_timestep(1)
    model.integrate_one_timestep(1)
    with pytest.raises(RuntimeError, match=r'needs steps 1\.\.k run in order'):
        model.mass_balance()
    model.reset()
    assert model.mass_balance().steps == 0


def test_t8_stream_state_import_restarts_balance():
    model = _decaying_batch(k=2, N=3, streaming=True)
    assert model.mass_balance().steps == 0
    model.step(.1)
    checkpoint = model.get_state()
    model.step(.1)
    model.set_state(checkpoint)
    assert model.mass_balance().steps == 0
    model.set_state({'A': np.array([1., 2., 3.])})
    report = model.mass_balance()
    assert report.t_start == report.t_end == checkpoint.current_time
    assert_array_equal(report['A'].start, [1., 2., 3.])
    first = model.step(.2)
    assert_bits(model.mass_balance()['A'].start, first.inventory_start['A'])
    assert model.mass_balance().steps == 1
    model.reset()
    assert model.mass_balance().steps == 0


def test_t8_generated_and_unknown_species():
    model = _decaying_batch()
    with pytest.raises(KeyError, match='missing'):
        model.mass_balance('missing')
    with pytest.raises(ValueError, match='generated'):
        model.mass_balance('TIME')
    acid = _acid_base_column()
    acid.solve(verbose=False)
    assert 'pH' not in acid.mass_balance().species
    with pytest.raises(ValueError, match='generated'):
        acid.mass_balance('pH')


def test_t9_instability_context_is_picklable():
    model = _decaying_batch(tend=20, negative_policy='allow', non_negative_rates=False)
    with pytest.warns(ReactionStepWarning), pytest.raises(NumericalInstabilityError) as caught:
        model.solve(verbose=False)
    error = caught.value
    assert error.species == 'A' and error.node == 0 and error.x is None
    assert error.time_index == model.mass_balance().steps + 1
    assert error.time == model.time[error.time_index]
    assert error.dt_max == pytest.approx(.0027852935634, rel=1e-6)
    assert 'Numerical instability' in str(error) and 'Adjust dt and dx manually' in str(error)
    assert isinstance(error.__cause__, FloatingPointError)
    copy = pickle.loads(pickle.dumps(error))
    assert type(copy) is NumericalInstabilityError is lab.NumericalInstabilityError
    assert str(copy) == str(error) and vars(copy) == vars(error)


def test_t9_stream_instability_uses_failed_location_and_committed_check(monkeypatch):
    model = _decaying_batch(k=2, N=3, streaming=True)
    model.dcdt['A'] = '-k*A*A'
    model.step(.1)
    state = model.get_state()
    expected = model.check(dt=.2).dt_max

    def fail(i, first):
        model.profiles['A'] = np.array([3., np.inf, np.nan])
        raise FloatingPointError('injected non-finite reaction stage')

    monkeypatch.setattr(model, '_operators', fail)
    with pytest.raises(NumericalInstabilityError, match='became non-finite at cell 1') as caught:
        model.step(.2)
    error = caught.value
    assert (error.species, error.node, error.value) == ('A', 1, np.inf)
    assert error.time_index == state.step_index + 1 and error.time == state.current_time + .2
    assert error.dt_max == expected
    assert_bits(model.get_state(), state)
    assert model.mass_balance().steps == 1


def test_t10_public_diagnostics_exports():
    names = ('NumericalCheck', 'MassBalance', 'NumericalInstabilityError',
             'NumericalStabilityWarning', 'TransportStabilityWarning', 'ReactionStepWarning')
    assert set(names) <= set(pml.__all__)
    assert set(names) <= set(dir(pml))
    assert all(isinstance(getattr(pml, name), type) for name in names)


@pytest.mark.parametrize('declaration, space, time, length_header, time_header', [
    (None, '', '', 'dx_max', 'dt_max'),
    ({'length': 'cm', 'time': 'yr'}, ' cm', ' yr', 'dx_max [cm]', 'dt_max [yr]'),
])
def test_check_report_displays_units_in_header_limits_and_summary(declaration, space, time,
                                                               length_header, time_header):
    model = Column(10, .5, .5, .01, w=1, ode_method='rk4', units=declaration)
    model.add_species(.9, 'A', 10., 0., 1., 'dirichlet', 0., 'flux')
    with pytest.warns(TransportStabilityWarning, match="species 'S' loses implicit positivity"):
        model.add_species(.1, 'S', 1e-18, 1., .1, 'flux', 0., 'flux')
    model.constants['k'] = 2.
    model.rates['R'] = 'k*A*S'
    model.dcdt.update(A='-R', S='-R*0.9/0.1')

    report = model.check()
    assert (report.length_unit, report.time_unit) == (space.strip() or None, time.strip() or None)
    expected = '\n'.join([
        f'Numerical check (dt = 0.01{time}, dx = 0.5{space})',
        f'species  quantity          value  limit  status  {length_header}  {time_header}',
        f'A        cell Peclet       0.05   2      ok      {"20":<{len(length_header)}}  -',
        f'A        Courant           0.02   1      ok      {"-":<{len(length_header)}}  0.5',
        f'A        diffusion number  0.4    1      ok      {"-":<{len(length_header)}}  0.025',
        f'S        cell Peclet       5e+17  2      FAIL    {"2e-18":<{len(length_header)}}  -',
        f'S        Courant           0.02   1      ok      {"-":<{len(length_header)}}  0.5',
        f'S        diffusion number  4e-20  1      ok      {"-":<{len(length_header)}}  2.5e+17',
        f'S        reaction step     0.2    2.785  ok      {"-":<{len(length_header)}}  0.1393',
        f'Stability limits: dx <= 2e-18{space}, dt <= 0.1393{time}.',
    ])
    assert str(report) == expected
    assert repr(report) == expected
    assert model.check(dt=1).summary() == (
        f'2 stability limits violated: S cell Peclet 5e+17 > 2 (dx <= 2e-18{space}); '
        f'S reaction step is unstable (dt <= 0.1393{time})'
    )


@pytest.mark.parametrize('declaration, time', [(None, ''), ({'time': 'd'}, ' d')])
def test_instability_advice_displays_declared_time_unit(declaration, time):
    model = _decaying_batch(tend=20, non_negative_rates=False, negative_policy='allow', units=declaration)
    with (pytest.warns(ReactionStepWarning, match='reaction step is unstable'),
          pytest.raises(NumericalInstabilityError) as caught):
        model.solve(verbose=False)
    assert str(caught.value) == (
        "Numerical instability at time index 47 (t = 4.7): species 'A' reached 5.239e+303 at cell 0. "
        f"Adjust dt and dx manually; check() suggests dt <= 0.002785{time}."
    )


@pytest.mark.parametrize('declaration, amount_unit, time_unit', [
    (None, None, None),
    ({'time': 'yr'}, None, 'yr'),
    ({'length': 'cm', 'time': 'yr', 'concentration': 'mmol/L'}, 'cm*mmol/L', 'yr'),
    ({'length': 'cm2/cm', 'concentration': 'mmol/L'}, 'cm2*mmol/cm/L', None),
])
def test_column_mass_balance_unit_is_complete_and_convertible(declaration, amount_unit, time_unit):
    model = Column(1, .5, .5, .25, units=declaration)
    model.add_species('A', theta=1, init_conc=2, mobile=False)
    model.solve(verbose=False)

    report = model.mass_balance()
    assert report.units == 'amount per bulk area (concentration x length)'
    assert (report.unit, report.time_unit) == (amount_unit, time_unit)
    t_end = '0.5' if time_unit is None else '0.5 yr'
    amount = report.units if amount_unit is None else f'{report.units}, {amount_unit}'
    assert str(report) == (f'Mass balance (t = 0 to {t_end}, 2 steps)\n{amount}\n'
                           'species  start  end  max relative residual\n'
                           'A        2      2    0')
    if amount_unit is not None:
        assert model.convert(1, report.unit, 'mmol/m2') == 10.0


def test_batch_mass_balance_has_concentration_and_time_units():
    model = Batch(1, .5, units={'time': 'd', 'concentration': 'mM'})
    model.add_species('A', 2)
    model.solve(verbose=False)
    report = model.mass_balance()
    assert (report.units, report.unit, report.time_unit) == ('concentration', 'mM', 'd')
    assert str(report) == ('Mass balance (t = 0 to 1 d, 2 steps)\n'
                           'concentration, mM\n'
                           'species  start  end   max relative residual\n'
                           'A        [2.]   [2.]  0')
