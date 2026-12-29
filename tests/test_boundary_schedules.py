"""Time-level, conservation, and lifecycle contracts for column boundaries."""

from copy import deepcopy
from itertools import accumulate, product
import pickle

import numpy as np
from numpy.testing import assert_allclose
import pytest

from porousmedialab import Column, desolver
from porousmedialab.lab import NegativeConcentrationError
from porousmedialab.richardsmodel import ColumnWaterFlow


KINDS = ('dirichlet', 'flux', 'total_flux')
SPLITTINGS = ('lie', 'strang')
FLUX_FIELDS = ('top_flux', 'top_advective', 'bottom_flux', 'bottom_advective')


def _top(t):
    return 1.0 + 0.3 * t


def _bottom(t):
    return 0.4 - 0.2 * t


def _column(*, kinds=('dirichlet', 'flux'), values=(1, 0), **kwargs):
    model = Column(1, .25, 1, .125, ode_method='rk4', **kwargs)
    model.add_species(.8, 'A', .6, 1, values[0], kinds[0], values[1], kinds[1])
    return model


def _assert_history_balance(model, name='A', idx=slice(None)):
    inventory = model.inventory(name, idx)
    flux = model.boundary_flux(name, idx)
    scale = np.max(np.abs(inventory)) + np.max(np.abs(flux.top_flux) + np.abs(flux.bottom_flux))
    assert np.max(np.abs(np.diff(inventory) + flux.top_flux[1:] + flux.bottom_flux[1:])) <= 1e-12 * scale


def _assert_window_balance(report):
    name = 'A'
    delta = report.inventory_end[name] - report.inventory_start[name]
    exchange = report.top_flux[name] + report.bottom_flux[name]
    expected = sum(getattr(report, term)[name] for term in
                   ('reaction_amounts', 'clamp_amounts', 'henry_amounts', 'acid_base_amounts'))
    scale = abs(report.inventory_end[name]) + abs(report.inventory_start[name]) + abs(exchange) + abs(expected)
    assert abs(delta + exchange - expected) <= 1e-12 * scale


def _wave_model(dx, top_kind, decay, *, streaming=False):
    k = np.sqrt(decay + 2j * np.pi)

    def wave(x, t):
        return np.real(np.exp(2j * np.pi * t - k * x))

    def top(t):
        return wave(0, t) if top_kind == 'dirichlet' else np.real(.8 * k * np.exp(2j * np.pi * t))

    def bottom(t):
        return wave(2, t)

    model = Column(2, dx, 1, dx / 2, splitting='strang' if decay else 'lie',
                   ode_method='rk4', negative_policy='allow', non_negative_rates=False, streaming=streaming)
    model.add_species(.8, 'A', 1, wave(model.x, 0), top(0), top_kind, bottom(0), 'dirichlet')
    if decay:
        model.constants['decay'] = decay
        model.rates['R'] = 'decay * A'
        model.dcdt['A'] = '-R'
    return model, wave, top, bottom


def _wave(dx, top_kind, decay, held):
    model, wave, top, bottom = _wave_model(dx, top_kind, decay)
    if held:
        for i, t in enumerate(model.time[1:], 1):
            model.change_boundary_conditions('A', i, top(t), top_kind, bottom(t), 'dirichlet')
            model.integrate_one_timestep(i)
    else:
        model.set_boundary('A', top=top, bottom=bottom)
        model.solve(verbose=False)
    if not decay:
        _assert_history_balance(model)
    return np.max(np.abs(model.A.concentration - wave(model.x[:, None], model.time)))


@pytest.mark.parametrize('kind,decay,held', [
    ('dirichlet', 0, False), ('flux', 0, False), ('dirichlet', 1.5, False), ('dirichlet', 0, True),
])
def test_t1_manufactured_wave_time_order(kind, decay, held):
    errors = [_wave(dx, kind, decay, held) for dx in (.1, .05, .025, .0125)]
    orders = np.log2(np.asarray(errors[:-1]) / errors[1:])
    if held:
        assert orders[-1] <= 1.1
    elif decay:
        assert orders[-1] >= 1.9
    else:
        assert np.all((1.95 <= orders[-2:]) & (orders[-2:] <= 2.05)), orders


@pytest.mark.parametrize('kinds', tuple(product(KINDS, repeat=2)))
@pytest.mark.parametrize('splitting', SPLITTINGS)
@pytest.mark.parametrize('streaming', [False, True])
def test_t2_boundary_budget_closes_for_all_kind_pairs(kinds, splitting, streaming):
    model = Column(1, .125, 1, .125, w=.5, ode_method='rk4', splitting=splitting, streaming=streaming)
    theta = .6 + .3 * np.exp(-model.x / .3)
    model.add_species(theta, 'A', .7 + .05 * model.x, 1, _top, kinds[0], _bottom, kinds[1],
                      phase='solid', density=2.1 + model.x / 2)
    if streaming:
        model.rates['R'] = '.1 * A'
        model.dcdt['A'] = '-R'
    for i in range(1, 9):
        if streaming:
            report = model.step(.125)
            _assert_window_balance(report)
            t0, t1, idx = report.t0, report.t1, -1
        else:
            model.integrate_one_timestep(i)
            t0, t1, idx = model.time[i - 1], model.time[i], i
        flux = model.boundary_flux('A', idx)
        for side, source, kind in zip(('top', 'bottom'), (_top, _bottom), kinds):
            amount = getattr(flux, f'{side}_flux')
            if kind == 'flux':
                amount -= getattr(flux, f'{side}_advective')
            if kind != 'dirichlet':
                assert amount == pytest.approx(-.125 * (source(t0) + source(t1)) / 2, abs=1e-12)
    if not streaming:
        _assert_history_balance(model)


def _temperature(t):
    day = 365 * t
    mean = 5 if day % 14 < 7 else -10
    return mean + 5 * np.sin(2 * np.pi * day)


def _freeze_thaw(splitting, streaming=False):
    model = Column(40, .2, .074, 1e-4, splitting=splitting, streaming=streaming)
    for name, D, initial in [('O2', 368, 0), ('TIC', 320, 0), ('Fe2', 127, 0), ('CO2g', 320, 0)]:
        kind, value = ('constant', .231) if name == 'O2' else ('flux', 0)
        model.add_species(.8, name, D, initial, value, kind, 0, 'flux', phase='aqueous')
    iron = np.where(((model.x > 5) & (model.x <= 15)) | ((model.x > 25) & (model.x <= 35)), 75, 0)
    for name, initial in [('OM', 15), ('FeOH3', iron)]:
        model.add_species(.2, name, 1e-18, initial, 0, 'flux', 0, 'flux', phase='solid')
    model.add_species(.99, 'Temperature', 281000, 5, _temperature, 'constant', 0, 'flux')
    model.add_partition_equilibrium('TIC', 'CO2g', 0.2 * 0.83)
    model.constants.update(k_OM=1, Km_O2=1e-3, Km_FeOH3=2, k8=1.4e5, Q10=4)
    model.rates['R1'] = 'Q10**((Temperature-5)/10) * k_OM * OM * O2 / (Km_O2 + O2)'
    model.add_rate('R2', 'Q10**((Temperature-5)/10) * k_OM * OM * FeOH3 / (Km_FeOH3 + FeOH3) * Km_O2 / (Km_O2 + O2)',
                   per='solid')
    model.add_rate('R8', 'k8 * O2 * Fe2', per='aqueous')
    model.dcdt.update(OM='-R1-R2', O2='-R1-R8', FeOH3='-4*R2+R8', Fe2='-R8+4*R2', TIC='R1+R2')
    return model


def _schedule_gas_exchange(model):
    for name, inlet in [('O2', .231), ('CO2g', 0)]:
        model.set_boundary(name, top=[(0, 'constant', inlet), (7 / 365, 'flux', 0),
                                      (14 / 365, 'constant', inlet), (21 / 365, 'flux', 0)])


def _count_factors(monkeypatch):
    factorize = desolver.factorize_transport_matrix
    calls = []

    def spy(matrix):
        calls.append(matrix.shape)
        return factorize(matrix)

    monkeypatch.setattr(desolver, 'factorize_transport_matrix', spy)
    return calls


@pytest.mark.parametrize('splitting', SPLITTINGS)
def test_t3_freeze_thaw_schedule_matches_manual_loop_bitwise(splitting, monkeypatch):
    manual, scheduled = (_freeze_thaw(splitting) for _ in range(2))
    _schedule_gas_exchange(scheduled)
    calls = _count_factors(monkeypatch)
    scheduled.solve(verbose=False)
    assert len(calls) == 6
    for i, t in enumerate(manual.time[1:], 1):
        for name, inlet in [('O2', .231), ('CO2g', 0)]:
            kind, value = ('constant', inlet) if t * 365 % 14 < 7 else ('flux', 0)
            manual.change_boundary_conditions(name, i, value, kind, 0, 'flux')
        manual.integrate_one_timestep(i)
    for name, species in scheduled.species.items():
        for key in ('concentration', 'rates'):
            assert species[key].tobytes() == manual.species[name][key].tobytes(), (name, key)
        for field in FLUX_FIELDS:
            assert getattr(scheduled.boundary_flux(name), field).tobytes() == getattr(
                manual.boundary_flux(name), field).tobytes(), (name, field)


@pytest.mark.parametrize('kinds', [('dirichlet', 'dirichlet'), ('flux', 'total_flux')])
def test_t4_constant_callable_and_table_match_number(kinds):
    numeric = _column(kinds=kinds, values=(1, .5))
    sourced = _column(kinds=kinds, values=(lambda t: 1, ([0, 1], [.5, .5])))
    for model in (numeric, sourced):
        model.solve(verbose=False)
    assert numeric.A.concentration.tobytes() == sourced.A.concentration.tobytes()
    for field in FLUX_FIELDS:
        old = getattr(numeric.boundary_flux('A'), field)
        new = getattr(sourced.boundary_flux('A'), field)
        np.testing.assert_array_max_ulp(old, new, maxulp=2)


def test_t4_single_knot_table_covers_a_zero_duration_history():
    models = [Column(1, .25, 0, .125) for _ in range(2)]
    for model, value in zip(models, (2, ([0], [2]))):
        model.add_species(.8, 'A', 1, 1, value, 'constant', 0, 'flux')
        model.solve(verbose=False)
    assert models[0].A.concentration.tobytes() == models[1].A.concentration.tobytes()


@pytest.mark.parametrize('start,step', [
    (np.nextafter(.25, -np.inf), 3), (.25, 3), (np.nextafter(.25, np.inf), 3), (.20, 2),
])
@pytest.mark.parametrize('streaming', [False, True])
def test_t5_schedule_switch_timing(start, step, streaming):
    model = _column(streaming=streaming)
    model.set_boundary('A', top=[(0, 'dirichlet', 1), (start, 'dirichlet', 2)])
    for i in range(1, 5):
        model.step(.125) if streaming else model.integrate_one_timestep(i)
        assert model.A.bc_top_value == (1 if i < step else 2)


def test_t5_schedule_on_accumulated_stream_clock():
    model = _column(streaming=True)
    model.set_boundary('A', top=[(0, 'dirichlet', 1), (1000, 'dirichlet', 2)])
    for _ in range(10_000):
        model.step(.1)
    assert model.A.bc_top_value == 1
    model.step(.1)
    assert model.A.bc_top_value == 2


def test_t5_exact_end_switch_when_tolerance_is_smaller_than_an_ulp():
    start = 1e12
    model = Column(1, .25, start + 1, .125, tstart=start, streaming=True)
    model.add_species(.8, 'A', .6, 1, 1, 'dirichlet', 0, 'flux')
    model.set_boundary('A', top=[(start, 'dirichlet', 1), (start + .125, 'dirichlet', 2)])
    model.step(.125)
    assert model.A.bc_top_value == 1
    model.step(.125)
    assert model.A.bc_top_value == 2


@pytest.mark.parametrize('streaming', [False, True])
def test_t6_value_updates_reuse_transport_factors(streaming, monkeypatch):
    model = _column(streaming=streaming)
    if streaming:
        model.step(.125)
    calls = _count_factors(monkeypatch)
    for value in (1.5, 1.25, 1.75):
        model.set_boundary('A', top=value)
        if streaming:
            report = model.step(.125)
            _assert_window_balance(report)
        else:
            assert model.A.concentration[0, 0] == value
            assert model.boundary_flux('A', 0).top_flux == 0
    assert not calls


def test_t6_streaming_reuses_two_schedule_operators(monkeypatch):
    model = _column(streaming=True)
    model.set_boundary('A', top=[(i / 4, 'flux' if i % 2 else 'dirichlet', i / 2) for i in range(12)])
    calls = _count_factors(monkeypatch)
    for _ in range(16):
        model.step(.125)
    assert len(calls) == 2


@pytest.mark.parametrize('streaming', [False, True])
def test_t7_callable_evaluates_once_at_each_level(streaming):
    calls = []

    def value(t):
        assert type(t) is float
        calls.append(t)
        return np.asarray(1 + t)

    model = Column(1, .25, 1, .025, streaming=streaming)
    model.add_species(.8, 'A', 1, 1, value, 'constant', 0, 'flux')
    if streaming:
        for _ in range(40):
            model.step(.025)
    else:
        model.solve(verbose=False)
    assert len(calls) == len(set(calls)) == 41


def _history_snapshot(model):
    return tuple((sp['concentration'].tobytes(), sp['rates'].tobytes(),
                  *(getattr(model.boundary_flux(name), key).tobytes() for key in FLUX_FIELDS),
                  model.profiles[name].tobytes(), sp['bc_top_value'], sp['bc_bot_value'])
                 for name, sp in model.species.items() if sp['int_transport'])


@pytest.mark.parametrize('streaming', [False, True])
def test_t7_callable_failure_leaves_the_entire_step_unchanged(streaming):
    problem = FloatingPointError('boundary input failed')

    def failing(t):
        if t >= 7 / 8:
            raise problem
        return _bottom(t)

    model = _column(streaming=streaming)
    model.add_species(.8, 'B', .6, 1, 1, 'dirichlet', failing, 'flux')
    model.set_boundary('A', top=[(0, 'dirichlet', _top), (.8, 'flux', 2)])
    for i in range(1, 7):
        model.step(.125) if streaming else model.integrate_one_timestep(i)
    snapshot = pickle.dumps(model.get_state()) if streaming else _history_snapshot(model)
    with pytest.raises(FloatingPointError) as caught:
        model.step(.125) if streaming else model.integrate_one_timestep(7)
    assert caught.value is problem
    assert snapshot == (pickle.dumps(model.get_state()) if streaming else _history_snapshot(model))
    assert model.A.bc_top_type == 'dirichlet'


def test_t7_solve_propagates_callback_floating_point_error_unchanged():
    model = _column()
    problem = FloatingPointError('boundary input failed')

    def failing(t):
        if t:
            raise problem
        return _top(t)

    model.set_boundary('A', top=failing)
    with pytest.raises(FloatingPointError) as caught:
        model.solve(verbose=False)
    assert caught.value is problem
    assert model.A.concentration[:, 1].tobytes() == np.zeros(model.N).tobytes()


@pytest.mark.parametrize('splitting', SPLITTINGS)
def test_t8_history_and_streaming_match_on_the_same_clock(splitting):
    history, stream = (_column(splitting=splitting, streaming=mode) for mode in (False, True))
    for model in (history, stream):
        model.set_boundary('A', top=[(0, 'dirichlet', _top), (.25, 'flux', _top),
                                     (.5, 'dirichlet', _top)], bottom=([0, .25, 1], [1, 2, 0]))
    history.solve(verbose=False)
    for i in range(1, 9):
        report = stream.step(.125)
        assert history.A.concentration[:, i].tobytes() == stream.state['A'].tobytes()
        for field in FLUX_FIELDS:
            assert getattr(history.boundary_flux('A', i), field) == getattr(report, field)['A']


@pytest.mark.parametrize('kind,decay', [('dirichlet', 0), ('flux', 0), ('dirichlet', 1.5)])
def test_t8_manufactured_wave_history_and_streaming_match_bitwise(kind, decay):
    history, _, top, bottom = _wave_model(.125, kind, decay)
    stream, _, _, _ = _wave_model(.125, kind, decay, streaming=True)
    for model in (history, stream):
        model.set_boundary('A', top=top, bottom=bottom)
    history.solve(verbose=False)
    for i in range(1, history.time.size):
        report = stream.step(history.dt)
        _assert_window_balance(report)
        assert history.A.concentration[:, i].tobytes() == stream.state['A'].tobytes()
        for field in FLUX_FIELDS:
            assert getattr(history.boundary_flux('A', i), field) == getattr(report, field)['A']


@pytest.mark.parametrize('splitting', SPLITTINGS)
def test_t8_freeze_thaw_history_and_streaming_match_bitwise(splitting):
    history, stream = (_freeze_thaw(splitting, streaming=mode) for mode in (False, True))
    width = history.dt
    history.time[:] = list(accumulate([width] * 740, initial=0.0))
    for model in (history, stream):
        _schedule_gas_exchange(model)
    history.solve(verbose=False)
    for i in range(1, 741):
        report = stream.step(width)
        for name, profile in stream.state.items():
            assert history.species[name]['concentration'][:, i].tobytes() == profile.tobytes()
            flux = history.boundary_flux(name, i)
            for field in FLUX_FIELDS:
                assert getattr(flux, field) == getattr(report, field)[name]


def test_t8_mixed_widths_checkpoint_and_model_pickle_replay():
    model = _column(streaming=True)
    model.set_boundary('A', top=_top, bottom=([0, 1], [0, 2]))
    widths = [.125, .0625, .0625, .125]
    model.step(widths[0])
    checkpoint = pickle.loads(pickle.dumps(model.get_state()))
    restored = pickle.loads(pickle.dumps(model))
    clone = deepcopy(model)
    expected_times = [.1875, .25, .375]
    for width, t1 in zip(widths[1:], expected_times):
        original, unpickled, copied = [m.step(width) for m in (model, restored, clone)]
        assert vars(unpickled) == vars(copied) == vars(original)
        assert original.t1 == t1
        assert model.A.bc_top_value == _top(t1)
        assert model.A.bc_bot_value == 2 * t1
        assert original.bottom_flux['A'] - original.bottom_advective['A'] == pytest.approx(
            -width * (original.t0 + t1), abs=1e-12)
    final = model.state['A'].tobytes()
    model.set_state(checkpoint)
    for width in widths[1:]:
        model.step(width)
    assert model.state['A'].tobytes() == final
    model.set_boundary('A', top=lambda t: 3 + t)
    assert vars(deepcopy(model).step(.125)) == vars(model.step(.125))


def test_t8_streaming_rolls_back_kinds_and_values_after_transport_failure(monkeypatch):
    model = _column(streaming=True)
    model.set_boundary('A', top=[(0, 'dirichlet', _top), (.125, 'flux', _top)])
    model.step(.125)
    before = pickle.dumps(model.get_state())
    expected = deepcopy(model).step(.125)
    operators = model._operators

    def fail_after_transport(*args):
        operators(*args)
        raise RuntimeError('after transport')

    monkeypatch.setattr(model, '_operators', fail_after_transport)
    with pytest.raises(RuntimeError, match='after transport'):
        model.step(.125)
    assert pickle.dumps(model.get_state()) == before
    assert (model.A.bc_top_type, model.A.bc_top_value) == ('dirichlet', _top(.125))
    monkeypatch.setattr(model, '_operators', operators)
    assert vars(model.step(.125)) == vars(expected)


def _check_exact_error(exception, expected, method, *args, **kwargs):
    with pytest.raises(exception) as caught:
        method(*args, **kwargs)
    assert str(caught.value) == expected


@pytest.mark.parametrize('value,error', [(True, TypeError), (1j, TypeError), (np.inf, ValueError)])
def test_t9_boundary_value_errors_leave_both_sides_unchanged(value, error):
    model = _column()
    before = _history_snapshot(model)
    _check_exact_error(
        error, f"Boundary value for 'A' bottom must be a finite real number, "
        f"a callable f(t) or a (times, values) table, got {value!r}",
        model.set_boundary, 'A', top=_top, bottom=value)
    assert _history_snapshot(model) == before
    model.integrate_one_timestep(1)
    assert model.A.bc_top_value == 1


@pytest.mark.parametrize('value', [([], []), ([0, 0], [1, 2]), ([0, 1], [1]),
                                   (['0', '1'], [1, 2]), ([0, 1], [1, np.nan]), ([0, np.inf], [1, 2])])
def test_t9_invalid_tables(value):
    model = _column()
    _check_exact_error(
        ValueError, "Boundary table for 'A' top needs strictly increasing finite times "
        "and finite values of the same length", model.set_boundary, 'A', top=value)


@pytest.mark.parametrize('streaming', [False, True])
def test_t9_table_domain_enforced_without_extrapolation(streaming):
    model = _column(streaming=streaming)
    spec = ([0., .125], [1., 2.])
    prefix = "Boundary table for 'A' top covers [0.0, 0.125] and cannot be evaluated at t="
    if not streaming:
        _check_exact_error(ValueError, prefix + '1.0', model.set_boundary, 'A', top=spec)
        return
    model.set_boundary('A', top=spec)
    model.step(.125)
    before = pickle.dumps(model.get_state())
    _check_exact_error(ValueError, prefix + '0.25', model.step, .125)
    assert pickle.dumps(model.get_state()) == before


@pytest.mark.parametrize('value', [np.nan, np.asarray([.1]), '1', False])
def test_t9_invalid_callable_result(value):
    model = _column()
    _check_exact_error(
        ValueError, f"Boundary value for 'A' top at t=0.0 must be a finite real number, got {value!r}",
        model.change_boundary_conditions, 'A', 1, lambda t: value, 'dirichlet', 0, 'flux')


@pytest.mark.parametrize('schedule', [[], [(0, 'flux')], [(False, 'flux', 0)], [(np.inf, 'flux', 0)],
                                      [(0, 'flux', 0), (0, 'flux', 1)], [(1, 'flux', 0), (0, 'flux', 1)]])
def test_t9_malformed_schedule(schedule):
    model = _column()
    _check_exact_error(ValueError, "Boundary schedule for 'A' top must be a list of "
                       "(t_start, kind, value) entries with strictly increasing finite t_start",
                       model.set_boundary, 'A', top=schedule)


def test_t9_schedule_first_entry_and_every_kind_validated_before_changes():
    model = _column(streaming=True)
    model.step(.125)
    _check_exact_error(ValueError, "Boundary schedule for 'A' bottom must start at or before t=0.125",
                       model.set_boundary, 'A', top=2, bottom=[(.25, 'flux', 1)])
    with pytest.raises(desolver.InvalidBoundaryConditionError) as original:
        desolver._validate_bc_combination('dirichlet', 'invalid')
    _check_exact_error(desolver.InvalidBoundaryConditionError, str(original.value),
                       model.set_boundary, 'A', top=2,
                       bottom=[(0, 'flux', 1), (.5, 'invalid', 2)])
    model.step(.125)
    assert model.A.bc_top_value == 1


def test_t9_immobile_and_legacy_untransported_boundary_behavior():
    model = _column()
    model.add_species(.5, 'Solid', init_conc=1, mobile=False)
    model.add_species(.5, 'Legacy', 0, 1, None, None, None, None, int_transport=False)
    _check_exact_error(ValueError, "Species 'Solid' is immobile (mobile=False) and takes no boundary conditions",
                       model.set_boundary, 'Solid', top=1)
    _check_exact_error(ValueError, "Species 'Legacy' is not transported (int_transport=False)",
                       model.set_boundary, 'Legacy', top=1)
    model.change_boundary_conditions('Legacy', 0, 2, 'dirichlet', 0, 'flux')
    assert model.Legacy.bc_top_value == 2


def test_t9_water_flow_boundary_source_rejected_in_either_order():
    model = _column()
    x = model.x
    faces = np.r_[x[0], (x[:-1] + x[1:]) / 2, x[-1]]
    storage = np.full((x.size, model.time.size), .8)
    flow = ColumnWaterFlow(x, faces, np.diff(faces), model.time, storage, storage,
                           np.zeros((faces.size, model.time.size - 1)))
    message = "Time-dependent boundary values are not supported for ColumnWaterFlow species ('A')"
    model.set_boundary('A', top=_top)
    _check_exact_error(ValueError, message, model.set_water_flow, flow, species='A')
    model.set_boundary('A', top=1)
    model.set_water_flow(flow, species='A')
    _check_exact_error(ValueError, message, model.set_boundary, 'A', bottom=_bottom)
    _check_exact_error(ValueError, message, model.change_boundary_conditions, 'A', 0,
                       _top, 'dirichlet', 0, 'flux')
    model.set_boundary('A', top=2)
    assert model.A.bc_top_value == 2


@pytest.mark.parametrize('streaming', [False, True])
def test_t9_negative_source_rejected_at_seed_and_before_step_writes(streaming):
    model = _column(streaming=streaming, negative_policy='raise', negative_tol=0)
    with pytest.raises(NegativeConcentrationError) as seed:
        model.add_species(.8, 'B', 1, 1, lambda t: -1, 'dirichlet', 0, 'flux')
    assert seed.value.stage == 'input' and seed.value.time_index == 0
    assert 'B' not in model.species
    model.set_boundary('A', top=lambda t: 1 - 8 * t)
    model.step(.125) if streaming else model.integrate_one_timestep(1)
    before = pickle.dumps(model.get_state()) if streaming else _history_snapshot(model)
    with pytest.raises(NegativeConcentrationError) as step:
        model.step(.125) if streaming else model.integrate_one_timestep(2)
    assert step.value.stage == 'input' and step.value.time_index == 2
    assert (pickle.dumps(model.get_state()) if streaming else _history_snapshot(model)) == before


def test_manual_source_attachment_interpolates_from_step_start_and_can_detach():
    model = _column()
    model.integrate_one_timestep(1)
    model.change_boundary_conditions('A', 2, ([.125, 1], [2, 9]), 'dirichlet', 0, 'flux')
    assert model.A.bc_top_value == 2
    assert model.profiles['A'][0] == 2
    assert model.A.concentration[0, 1] == 1
    model.A.bc_top_value = 99
    model.integrate_one_timestep(2)
    assert model.A.concentration[0, 2] == 3
    _assert_history_balance(model, idx=slice(0, 3))
    model.change_boundary_conditions('A', 3, 5, 'dirichlet', 0, 'flux')
    model.integrate_one_timestep(3)
    assert model.A.concentration[0, 3] == 5


@pytest.mark.parametrize('streaming', [False, True])
def test_t10_strang_repins_to_start_then_end(streaming, monkeypatch):
    model = _column(splitting='strang', streaming=streaming)
    model.set_boundary('A', top=_top)
    model.dcdt['A'] = '-A'
    half = model._half_reaction_step
    transport = model.transport_integrate_one_element
    levels = []

    def spy_half(*args, **kwargs):
        half(*args, **kwargs)
        levels.append(model.profiles['A'][0])

    def spy_transport(*args, **kwargs):
        transport(*args, **kwargs)
        levels.append(model.profiles['A'][0])

    monkeypatch.setattr(model, '_half_reaction_step', spy_half)
    monkeypatch.setattr(model, 'transport_integrate_one_element', spy_transport)
    model.step(.125) if streaming else model.integrate_one_timestep(1)
    assert levels == [_top(0), _top(.125), _top(.125)]


def test_two_node_budget_uses_both_dirichlet_face_means():
    model = Column(1, 1, 1, .125, w=.5)
    model.add_species(.8, 'A', 1, 1, _top, 'dirichlet', _bottom, 'dirichlet')
    model.solve(verbose=False)
    _assert_history_balance(model)
    top = .8 * np.array([_top(t) for t in model.time])
    bottom = .8 * np.array([_bottom(t) for t in model.time])
    face = (-np.diff(np.vstack([top, bottom]), axis=0) + .25 * (top + bottom))[0]
    assert_allclose(model.boundary_flux('A').top_flux[1:],
                    -.125 * (face[:-1] + face[1:]) / 2 - .5 * np.diff(top), atol=1e-14)


def test_reset_discards_scheduled_boundary_end_after_failed_step():
    used = _column(values=(0.0, 0.0))
    used.add_species('B', theta=1.0, init_conc=-1.0, mobile=False, negative_policy='raise')
    used.set_boundary('A', top=('dirichlet', ([0.0, 0.125, 1.0], [0.0, 5.0, 5.0])))
    with pytest.raises(NegativeConcentrationError, match="'B'"):
        used.solve(verbose=False)

    used.reset()
    used.species['B'].concentration[:, 0] = 1.0
    used.set_boundary('A', top=('dirichlet', 0.0))
    used.solve(verbose=False)

    fresh = _column(values=(0.0, 0.0))
    fresh.add_species('B', theta=1.0, init_conc=1.0, mobile=False, negative_policy='raise')
    fresh.solve(verbose=False)
    for name in ('A', 'B'):
        assert used.species[name].concentration.tobytes() == fresh.species[name].concentration.tobytes()
    for field in FLUX_FIELDS:
        assert getattr(used.boundary_flux('A'), field).tobytes() == getattr(fresh.boundary_flux('A'), field).tobytes()
