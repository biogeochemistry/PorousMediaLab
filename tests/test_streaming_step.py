"""Contracts for the rolling step, exchanges, and driver checkpoints."""

from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
import gc
import pickle
import tracemalloc

import numpy as np
from numexpr import necompiler
import pytest

from porousmedialab import Batch, Column, NegativeConcentrationError, StepReport, StepState
from porousmedialab import desolver, rosenbrock
from porousmedialab.lab import ClampCount, Lab, NumericalInstabilityError, _StepLedger


H = 1 / 128
METHODS = ('scipy', 'scipy_sequential', 'rk4', 'butcher5', 'batched_stiff')
AMOUNTS = ('reaction_amounts', 'clamp_amounts', 'henry_amounts', 'acid_base_amounts')


def assert_bits(actual, expected):
    if isinstance(expected, np.ndarray):
        assert actual.dtype == expected.dtype
        assert actual.shape == expected.shape
        assert actual.tobytes() == expected.tobytes()
    elif isinstance(expected, Mapping):
        assert tuple(actual) == tuple(expected)
        for key in expected:
            assert_bits(actual[key], expected[key])
    elif is_dataclass(expected):
        for field in fields(expected):
            assert_bits(getattr(actual, field.name), getattr(expected, field.name))
    elif isinstance(expected, (float, np.floating)):
        assert np.float64(actual).tobytes() == np.float64(expected).tobytes()
    elif type(expected) in (tuple, list):
        assert len(actual) == len(expected)
        for left, right in zip(actual, expected):
            assert_bits(left, right)
    else:
        assert actual == expected


def assert_closure(report, fourier=0):
    for name in report.inventory_start:
        start, end = report.inventory_start[name], report.inventory_end[name]
        exchanges = [getattr(report, term)[name] for term in AMOUNTS]
        outward = report.top_flux[name] + report.bottom_flux[name] + report.nonlocal_[name]
        scale = np.maximum(1, np.maximum(abs(start), np.maximum(abs(end),
                           abs(outward) + sum(map(abs, exchanges)))))
        tol = max(1e-12, 16 * np.finfo(float).eps * (1 + fourier))
        assert np.all(abs(end - start + outward - sum(exchanges)) <= tol * scale)


def column(streaming, method='rk4', splitting='lie', *, width=H, steps=6, **kwargs):
    model = Column(1, .125, width * steps, width, w=.01, ode_method=method,
                   splitting=splitting, streaming=streaming, **kwargs)
    model.add_species(.7 + .1 * model.x, 'A', .02, 2 - model.x, 2, 'dirichlet', -.01, 'flux')
    return model


def add_carbonate(model, *, henry=True):
    entries = [('G', .7, .2), ('DIC', 2., .8), ('Bg', -1., .8)]
    if isinstance(model, Column):
        for name, value, theta in entries:
            model.add_species(theta, name, 0, value, None, None, None, None, int_transport=False)
    else:
        model.add_species('A', 1.)
        for name, value, _ in entries:
            model.add_species(name, value, allow_negative=name == 'Bg')
    if henry:
        model.add_partition_equilibrium('A', 'G', 2.)
    model.add_acid(['CO2aq', 'HCO3', 'CO3'], [6.4, 10.3], total='DIC')
    model.add_background_charge('Bg')
    model.add_water_diagnostics()
    model.set_acid_base_constants(conc_to_molar=1e-3)
    model.constants['k'] = .07
    model.rates['source'] = 'k*A + 0.001*HCO3'
    model.dcdt['DIC'] = 'source' if isinstance(model, Column) else 'source*(1+TIME)'
    if isinstance(model, Column):
        model.dcdt['A'] = '-source'


def carbonate(streaming, method, kind='strang'):
    options = dict(streaming=streaming, rtol=1e-9, atol=1e-12)
    if kind in ('lie', 'strang'):
        model = column(method=method, splitting=kind, **options)
    else:
        model = Batch(6 * H, H, method, N=kind, **options)
    add_carbonate(model)
    return model


def assert_column_flux(report, history, i):
    for name in report.inventory_start:
        for field, amount in vars(history.boundary_flux(name, i)).items():
            assert_bits(getattr(report, field)[name], amount)


def assert_slots(stream, history, i):
    for name, entry in history.species.items():
        assert_bits(stream.profiles[name], entry.concentration[:, i])
        for field in ('rates', 'alpha'):
            if field in entry:
                assert_bits(stream.species[name][field][:, 1], entry[field][:, i])
    for name, entry in history.diagnostics.items():
        for field in ('concentration', 'alpha'):
            if field in entry:
                assert_bits(stream.diagnostics[name][field][:, 1], entry[field][:, i])
    for name, values in history.estimated_rates.items():
        assert_bits(stream.estimated_rates[name][:, 0], values[:, i - 1])


@pytest.mark.parametrize('kind', ['lie', 'strang', 1, 6])
@pytest.mark.parametrize('method', METHODS)
def test_step_matches_solve_bitwise(method, kind):
    history, stream = (carbonate(mode, method, kind) for mode in (False, True))
    history.solve(verbose=False)
    for i in range(1, 7):
        report = stream.step(H)
        assert_slots(stream, history, i)
        assert_closure(report)
        if isinstance(stream, Column):
            assert_column_flux(report, history, i)
        ratio = (1 if isinstance(stream, Column) else stream.henry_law_equations[0].get('gas_water_ratio', 1))
        np.testing.assert_allclose(report.henry_amounts['A'] + ratio * report.henry_amounts['G'], 0,
                                   atol=1e-13, rtol=0)
        np.testing.assert_equal(report.acid_base_amounts['DIC'], 0)
    assert_bits(stream.reaction_solver_stats, history.reaction_solver_stats)
    assert_bits(stream.clamp_count, history.clamp_count)


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
def test_boundary_updates_and_widths_match_history(splitting):
    widths = H, H / 2, H / 4, H / 8, H
    grid = np.r_[0, np.cumsum(widths)]
    history = column(False, splitting=splitting, steps=len(widths))
    history.time[:] = grid
    stream = column(True, splitting=splitting)
    history.dcdt['A'] = stream.dcdt['A'] = '-0.5*A'
    for i, (h, value) in enumerate(zip(widths, (2, 1.9, 1.8, 1.8, 1.7)), 1):
        bottom = 'flux' if i < 3 else 'total_flux'
        stream.change_boundary_conditions('A', None, value, 'constant', -.01, bottom)
        history.dt = h
        history.template_AL_AR('A')
        history.change_boundary_conditions('A', i, value, 'constant', -.01, bottom)
        history._build_transport_rhs('A')
        history.integrate_one_timestep(i)
        report = stream.step(h)
        assert_slots(stream, history, i)
        assert_column_flux(report, history, i)
        assert_closure(report)
        assert_bits(stream.boundary_flux('A', -1, rate=True).top_flux, report.top_flux['A'] / h)
        assert_bits(stream.time, grid[i - 1:i + 1])
        assert stream.dt == H


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
def test_twenty_half_steps_match_half_width_grid(splitting):
    stream = column(True, splitting=splitting)
    history = column(False, splitting=splitting, width=H / 2, steps=20)
    history.dcdt['A'] = stream.dcdt['A'] = '-0.5*A'
    history.solve(verbose=False)
    for i in range(1, 21):
        report = stream.step(H / 2)
        assert_slots(stream, history, i)
        assert_column_flux(report, history, i)


def legacy_acid(streaming):
    model = column(streaming, splitting='strang')
    model.add_species(.7 + .1 * model.x, 'Aion', .02, .3, .3, 'dirichlet', 0., 'flux')
    model.add_acid(['A', 'Aion'], 6.4)
    model.dcdt['A'] = '-0.01 * A'
    return model


def test_legacy_startup_redistribution_is_reported():
    model, history = legacy_acid(True), legacy_acid(False)
    history.solve(verbose=False)
    for i in range(1, 7):
        report = model.step(H)
        assert_closure(report)
        assert_slots(model, history, i)
        assert_column_flux(report, history, i)
        assert abs(report.acid_base_amounts['A']) > 0
        assert abs(report.acid_base_amounts['A'] + report.acid_base_amounts['Aion']) < 1e-13


def test_raw_reaction_endpoint_and_import_anchor():
    model = Batch(1, H, 'rk4', streaming=True)
    model.add_species('A', .1)
    model.dcdt['A'] = '-1'
    report = model.step(.25)
    np.testing.assert_allclose(report.reaction_amounts['A'], -.25, rtol=0, atol=1e-15)
    np.testing.assert_allclose(report.clamp_amounts['A'], .15, rtol=0, atol=1e-15)
    assert report.clamp_count == report.clamp_counts.by_species['A'] == 1
    assert_closure(report)
    model.set_state({'A': [.3]})
    imported = model.step(.125)
    assert_bits(imported.inventory_start['A'], np.array([.3]))
    assert_closure(imported)


def test_closure_at_large_fourier_number():
    model = Column(1, .05, 1, 1, streaming=True)
    model.add_species(.8, 'A', 2.5, 1 + np.sin(model.x), 1., 'dirichlet', 0., 'total_flux')
    assert_closure(model.step(1), fourier=1000)


@pytest.mark.parametrize('kind,method', [('strang', 'batched_stiff'), (6, 'scipy')])
def test_checkpoint_replays_retries_and_can_move_between_models(kind, method):
    model = carbonate(True, method, kind)
    cold = model.get_state()
    model.step(H)
    checkpoint = pickle.loads(pickle.dumps(model.get_state()))
    assert isinstance(checkpoint, StepState)
    binding_ids = {name: id(a) for name, a in model._acid_base_bindings.items()}
    for pieces in (2, 4, 8):
        model.set_state(checkpoint)
        control = carbonate(True, method, kind)
        control.step(H)
        model.step(H)
        model.set_state(checkpoint)
        assert_bits(model.get_state(), checkpoint)
        for _ in range(pieces):
            assert_bits(model.step(H / pieces), control.step(H / pieces))
        assert_bits(model.get_state(), control.get_state())
    assert {name: id(a) for name, a in model._acid_base_bindings.items()} == binding_ids
    model.reset()
    assert_bits(model.get_state(), cold)
    model.set_state(checkpoint)
    fresh = carbonate(True, method, kind)
    fresh.set_state(checkpoint)
    assert_bits(model.step(H / 2), fresh.step(H / 2))
    model.set_state(cold)
    assert_bits(model.get_state(), cold)


@pytest.mark.parametrize('stage', ['pre_run_methods', 'transport_integrate_one_element',
                                   '_half_reaction_step', '_equilibrate', 'report', 'interrupt'])
def test_step_failure_rolls_back_every_stage(monkeypatch, stage):
    model = carbonate(True, 'batched_stiff')
    control = carbonate(True, 'batched_stiff')
    for reactor in (model, control):
        reactor.add_species(.7, 'B', .02, 1, 0, 'flux', 0, 'flux')
    if stage != 'pre_run_methods':
        model.step(H)
        control.step(H)
    snapshot = model.get_state()
    balance = model.mass_balance()
    bindings = {name: id(a) for name, a in model._acid_base_bindings.items()}
    interrupted = stage == 'interrupt'
    owner = _StepLedger if stage in ('report', 'interrupt') else model
    if interrupted:
        stage = 'report'
    original = getattr(owner, stage)

    def fail_after(*args, **kwargs):
        original(*args, **kwargs)
        if interrupted:
            raise KeyboardInterrupt('injected')
        raise FloatingPointError('injected')

    with monkeypatch.context() as patch:
        patch.setattr(owner, stage, fail_after)
        with pytest.raises(KeyboardInterrupt if interrupted else NumericalInstabilityError,
                           match='injected' if interrupted else 'Numerical instability') as error:
            model.step(H / 2)
    if not interrupted:
        assert isinstance(error.value.__cause__, FloatingPointError)
        assert error.value.time_index == snapshot.step_index + 1
        assert error.value.time == snapshot.current_time + H / 2
        assert error.value.x == model.x[error.value.node]
    assert_bits(model.get_state(), snapshot)
    assert_bits(model.mass_balance(), balance)
    assert model.dt == H
    assert model.A.B is None
    assert {name: id(a) for name, a in model._acid_base_bindings.items()} == bindings
    assert_bits(model.step(H / 2), control.step(H / 2))


def test_negative_error_uses_logical_clock_and_rolls_back():
    model = Batch(1, H, 'rk4', streaming=True, negative_policy='raise')
    model.add_species('A', .1)
    model.dcdt['A'] = '-1'
    model.step(H)
    model.step(H)
    saved = model.get_state()
    with pytest.raises(NegativeConcentrationError, match='reaction stage of step 3') as error:
        model.step(.25)
    assert error.value.time_index == 3
    assert error.value.time == 2 * H + .25
    assert_bits(model.get_state(), saved)


def test_negative_error_in_second_strang_half_rolls_back_transport():
    def reactor():
        model = column(True, splitting='strang', negative_policy='raise')
        model.add_species(.7, 'B', 0, .1, None, None, None, None, int_transport=False)
        model.dcdt['B'] = '-1'
        model.step(H)
        model.change_boundary_conditions('A', None, 2.2, 'dirichlet', -.01, 'flux')
        return model

    model, control = reactor(), reactor()
    saved = model.get_state()
    with pytest.raises(NegativeConcentrationError, match='reaction stage of step 2') as error:
        model.step(.125)
    assert error.value.species == 'B'
    assert error.value.time_index == 2 and error.value.time == H + .125
    assert error.value.value == pytest.approx(.1 - H - .125)
    assert_bits(model.get_state(), saved)
    assert_bits(model.step(H / 2), control.step(H / 2))


def test_failed_warm_profile_import_rolls_back_live_chemistry(monkeypatch):
    model, control = (carbonate(True, 'batched_stiff') for _ in range(2))
    for reactor in (model, control):
        reactor.step(H)
    saved = model.get_state()
    update = model._update_acid_base_diagnostics

    def fail_after_diagnostics(i, pH):
        update(i, pH)
        np.testing.assert_array_less(saved.bindings['_pml_alpha_CO2aq'],
                                     model._acid_base_bindings['_pml_alpha_CO2aq'])
        raise FloatingPointError('D5 refresh failure')

    profiles = model.state
    profiles['DIC'] *= 1.5
    with monkeypatch.context() as patch:
        patch.setattr(model, '_update_acid_base_diagnostics', fail_after_diagnostics)
        with pytest.raises(FloatingPointError, match='D5 refresh failure'):
            model.set_state(profiles)
    assert_bits(model.get_state(), saved)
    assert_bits(model.step(H / 2), control.step(H / 2))


@pytest.mark.parametrize('dt', [0, -1, np.nan, np.inf, True, np.bool_(True), '1', np.array(1)])
def test_invalid_width_rejected_without_state_change(dt):
    model = column(True)
    saved = model.get_state()
    with pytest.raises(ValueError) as error:
        model.step(dt)
    assert str(error.value) == f'dt must be a positive finite number, got {dt!r}'
    assert_bits(saved, model.get_state())


def test_clock_needs_finite_progress_and_nonzero_strang_half():
    model = Batch(1, H, tstart=1, streaming=True)
    with pytest.raises(ValueError, match='^dt must advance time to a finite value$'):
        model.step(np.nextafter(0., 1.))
    model = column(True, splitting='strang')
    model.dcdt['A'] = '-A'
    with pytest.raises(ValueError, match='^dt is too small for a Strang half step$'):
        model.step(np.nextafter(0., 1.))
    model = Batch(1, H, streaming=True)
    model.step(2.)
    assert model.current_time == 2.


@pytest.mark.parametrize('name,args', [('step', (H,)), ('get_state', ()), ('set_state', ({},)), ('state', None)])
def test_history_rejects_streaming_api(name, args):
    model = column(False)
    with pytest.raises(RuntimeError, match=rf'^{name}\(\) requires streaming=True$'):
        if args is None:
            getattr(model, name)
        else:
            getattr(model, name)(*args)


@pytest.mark.parametrize('name,args', [('solve', ()), ('integrate_one_timestep', (1,)),
                                      ('transport_integrate', (1,)), ('reconstruct_rates', ()),
                                      ('save_results_in_hdf5', ()),
                                      ('change_concentration_profile', ('A', 1, None))])
def test_streaming_rejects_indexed_and_export_api(name, args):
    model = column(True)
    with pytest.raises(RuntimeError) as error:
        getattr(model, name)(*args)
    hint = '. Use set_state()' if name == 'change_concentration_profile' else ''
    assert str(error.value) == f'{name}() requires streaming=False{hint}'


@pytest.mark.parametrize('name,args', [
    ('update_matrices_due_to_bc', ('A', 1)), ('transport_integrate_one_element', ('A', 1)),
    ('reactions_integrate', (1,)), ('reactions_integrate_scipy', (1,)),
    ('reactions_integrate_vectorized', (1,)), ('reactions_integrate_batched', (1,)),
    ('henry_equilibrium_integrate', (1,)), ('acid_base_equilibrium_solve', (1,)),
    ('acid_base_solve_ph', (1,)), ('acid_base_update_concentrations', (1,)),
])
def test_indexed_stages_reject_calls_between_steps(name, args):
    model = carbonate(True, 'rk4')
    for started in (False, True):
        if started:
            model.step(H)
        saved = model.get_state()
        with pytest.raises(RuntimeError, match=rf'^{name}\(\) requires streaming=False$'):
            getattr(model, name)(*args)
        assert_bits(model.get_state(), saved)


@pytest.mark.parametrize('kind', ['strang', 6])
@pytest.mark.parametrize('name', ['pre_run_methods', 'add_time_variable',
                                 'create_acid_base_system', 'init_rates_arrays'])
@pytest.mark.parametrize('warm', [False, True])
def test_setup_methods_reject_streaming_calls(kind, name, warm):
    model = carbonate(True, 'rk4', kind)
    if warm:
        model.step(H)
        assert np.any(model.estimated_rates['source'][:, 0])
    saved = model.get_state()
    message = ('streaming model structure changed' if warm and name != 'init_rates_arrays'
               else rf'^{name}\(\) requires streaming=False$')
    with pytest.raises(RuntimeError, match=message):
        getattr(model, name)()
    assert_bits(model.get_state(), saved)


def test_streaming_batch_acid_recipe_can_retry_first_step():
    model = Batch(1, H, 'rk4', streaming=True)
    for name, value in [('H2CO3', .001), ('HCO3', .01), ('CO3', .0001), ('Na', .1)]:
        model.add_species(name, value)
    model.add_acid(['H2CO3', 'HCO3', 'CO3'], [6.35, 10.33], charge=0)
    model.add_ion('Na', charge=1)
    with pytest.raises(RuntimeError, match=r'^create_acid_base_system\(\) requires streaming=False$'):
        model.create_acid_base_system()
    cold = model.get_state()
    model.step(H)
    assert {'TIME', 'pH'} <= model.species.keys()
    model.set_state(cold)
    assert_bits(model.get_state(), cold)
    assert model.step(H / 2).t1 == H / 2


@pytest.mark.parametrize('changed', ['henry', 'dcdt', 'rates', 'functions', 'background', 'water', 'total'])
def test_checkpoint_rejects_different_chemistry(changed):
    source, target = (carbonate(True, 'rk4', 6) for _ in range(2))
    source.step(H)
    if changed == 'henry':
        target.henry_law_equations.clear()
    elif changed == 'dcdt':
        target.dcdt['DIC'] = '-source'
    elif changed == 'rates':
        target.rates['source'] = 'k*A'
    elif changed == 'functions':
        target.functions['scale'] = 'A + 1'
    elif changed == 'background':
        target._background_charge = None
    elif changed == 'water':
        target._water_diagnostic_names = ('OH', 'H')
    else:
        target.diagnostics.HCO3['total'] = 'G'
    before = target.get_state()
    with pytest.raises(ValueError, match='^state does not match this streaming model$'):
        target.set_state(source.get_state())
    assert_bits(target.get_state(), before)


@pytest.mark.parametrize('field,key,value', [
    ('profiles', 'A', None), ('profiles', 'pH', np.zeros((9, 1))),
    ('profiles', 'A', np.full(9, 3, dtype=np.int64)),
    ('profiles', 'A', np.full(9, np.nan)), ('profiles', 'A', np.full(9, np.inf)),
    ('species_slots', 'A', {'concentration': np.zeros((9, 2))}),
    ('species_slots', 'A', {'concentration': np.full((9, 2), np.inf), 'rates': np.zeros((9, 2))}),
    ('species_slots', 'pH', {'concentration': np.zeros((9, 2)), 'rates': np.zeros((1, 2))}),
    ('diagnostic_slots', 'HCO3', {'concentration': np.zeros((9, 2)), 'alpha': np.zeros(9)}),
    ('estimated_rates', 'source', np.zeros((9, 1))),
    ('bindings', '_pml_alpha_HCO3', np.zeros(1)),
    ('boundary', 'A', (((0.,),) * 4, (0.,) * 4)),
    ('boundary', 'A', ((('a', 'b'),) * 4, (0.,) * 4)),
    ('boundary', 'A', (((0., 0.),) * 4, ('a',) * 4)),
    ('boundary', 'A', (((0., np.inf),) * 4, (0.,) * 4)),
    ('boundary', 'A', (((0., 0.),) * 4, (True,) * 4)),
])
def test_checkpoint_rejects_malformed_payload_atomically(field, key, value):
    model = carbonate(True, 'rk4')
    model.step(H)
    model.change_boundary_conditions('A', None, 2.5, 'dirichlet', -.01, 'flux')
    model._build_transport_rhs('A')
    before, broken = model.get_state(), model.get_state()
    payload = getattr(broken, field)
    if value is None:
        del payload[key]
    else:
        payload[key] = value
    rhs = model.A.B
    with pytest.raises(ValueError, match='^state does not match this streaming model$'):
        model.set_state(broken)
    assert model.A.B is rhs
    assert_bits(model.get_state(), before)


@pytest.mark.parametrize('field,value,warm', [
    ('slot_times', np.zeros(1), False),
    ('started', 1, True), ('acid_base_ready', 1, True),
    ('acid_base_ready', False, True), ('acid_base_ready', True, False),
    ('current_time', 'broken', True), ('current_time', np.nan, True),
    ('current_time', False, False), ('step_index', None, True),
    ('step_index', True, True), ('step_index', -1, True),
    ('step_index', 0, True), ('step_index', 1, False),
    ('last_width', 'broken', True), ('last_width', np.inf, True),
    ('last_width', -1., True), ('last_width', H, False),
    ('reaction_solver_stats', 'broken', True), ('clamp_counts', 'broken', True),
    ('clamp_counts', ClampCount(by_species='broken'), True),
    ('ph_state', (True, None, (1., -1.)), True),
    ('ph_state', (None, None, ('broken', np.nan)), False),
    ('ph_state', (None, None, (np.inf, np.nan)), False),
    ('ph_state', (7., None, (np.nan, -1.)), True),
])
def test_checkpoint_rejects_malformed_metadata_atomically(field, value, warm):
    model = carbonate(True, 'rk4')
    if warm:
        model.step(H)
        model._build_transport_rhs('A')
    rhs, before = model.A.B, model.get_state()
    broken = replace(before, **{field: value})
    with pytest.raises(ValueError, match='^state does not match this streaming model$'):
        model.set_state(broken)
    assert model.A.B is rhs
    assert_bits(model.get_state(), before)


def test_checkpoint_restores_read_only_float64_profile_with_due_pin():
    model = column(True)
    model.change_boundary_conditions('A', None, 2.5, 'dirichlet', -.01, 'flux')
    checkpoint = model.get_state()
    checkpoint.profiles['A'].setflags(write=False)
    model.set_state(checkpoint)
    assert_bits(model.get_state(), checkpoint)
    model.step(H)
    assert model.state['A'][0] == 2.5


def test_constructor_flags_modes_and_schema_validation():
    with pytest.raises(ValueError, match='^streaming must be True or False, got 1$'):
        Batch(1, H, streaming=1)
    with pytest.raises(ValueError, match='^streaming requires finite tstart and tend with tend >= tstart$'):
        Batch(0, H, tstart=1, streaming=True)
    with pytest.raises(ValueError, match='^dt must be a positive finite number, got 0$'):
        Batch(1, 0, streaming=True)
    with pytest.raises(NotImplementedError, match='step must be implemented by a Lab subclass'):
        Lab(1, H, streaming=True).step(H)
    model = column(True)
    with pytest.raises(AttributeError):
        model.streaming = False
    with pytest.raises(ValueError, match='^state does not match this streaming model$'):
        model.set_state(Batch(1, H, streaming=True).get_state())
    with pytest.raises(TypeError, match='^state must be a StepState or a mapping of species profiles$'):
        model.set_state([])
    with pytest.raises(ValueError, match='^ColumnWaterFlow requires streaming=False$'):
        model.set_water_flow(object(), species='A')


@pytest.mark.parametrize('row', [np.zeros((9, 1)), np.full(9, np.inf), np.full(9, 1j)])
def test_invalid_mapping_profile_is_atomic(row):
    model = column(True)
    saved = model.get_state()
    with pytest.raises(ValueError) as error:
        model.set_state({'A': row})
    assert str(error.value) == "state profile for 'A' must be a finite real array of shape (9,)"
    assert_bits(model.get_state(), saved)


def test_mapping_keys_policy_and_ownership():
    model = column(True, negative_policy='raise')
    model.step(H)
    saved = model.get_state()
    for mapping in ({}, {'A': np.ones(9), 'extra': np.ones(9)}):
        with pytest.raises(ValueError, match='^state must contain exactly the registered physical species$'):
            model.set_state(mapping)
    with pytest.raises(NegativeConcentrationError) as error:
        model.set_state({'A': np.full(9, -1.)})
    assert (error.value.stage, error.value.time_index, error.value.time) == ('input', 1, H)
    assert_bits(model.get_state(), saved)
    row = np.full(9, 1.5)
    model.set_state({'A': row})
    row[:] = 0
    exported = model.state
    exported['A'][:] = 0
    saved.profiles['A'][:] = 0
    np.testing.assert_equal(model.state['A'], np.full(9, 1.5))


def test_structure_frozen_and_boundary_setup_seeds():
    model = column(True)
    model.change_boundary_conditions('A', 0, 3, 'constant', 0, 'flux')
    with pytest.raises(ValueError, match='streaming boundary value must be finite and real'):
        model.change_boundary_conditions('A', 0, 7, 'constant', 'bad', 'flux')
    assert model.state['A'][0] == 3
    model.step(H)
    with pytest.raises(ValueError, match='next step index 2$'):
        model.change_boundary_conditions('A', 0, 4, 'constant', 0, 'flux')
    with pytest.raises(RuntimeError, match='streaming model structure changed'):
        model.add_species(1, 'B', 1, 0, 0, 'flux', 0, 'flux')
    model.dcdt['unregistered'] = '-A'
    with pytest.raises(RuntimeError, match='streaming model structure changed'):
        model.step(H)
    del model.dcdt['unregistered']
    model.dcdt['A'] = '-A'
    with pytest.raises(RuntimeError, match='streaming model structure changed'):
        model.step(H)
    model.reset()
    assert (model.current_time, model.step_index, model.state['A'][0]) == (0, 0, 3)
    assert_closure(model.step(H))


def assert_cold_column_current(model, profile):
    assert_bits(model.A.concentration[:, -1], profile)
    assert_bits(model.inventory('A', -1), model.inventory('A', 0))
    assert_bits(model.estimate_flux_at_top('A', -1, order=1),
                model.estimate_flux_at_top('A', 0, order=1))
    for rate in (False, True):
        assert not any(vars(model.boundary_flux('A', -1, rate=rate)).values())
    assert not np.any(model.A.rates)


def test_current_slot_before_first_step_after_import_and_after_reset():
    model = column(True)
    seed = 2 - model.x
    assert_cold_column_current(model, seed)
    model.change_boundary_conditions('A', 0, 3, 'dirichlet', 0, 'flux')
    seed[0] = 3
    assert_cold_column_current(model, seed)
    imported = 4 - 2 * model.x
    model.set_state({'A': imported})
    assert_cold_column_current(model, imported)
    model.step(H)
    model.reset()
    assert_cold_column_current(model, seed)


def test_cold_boundary_pin_after_import_preserves_interior_reset_seed():
    model = column(True)
    imported = np.full(model.N, 9.)
    model.set_state({'A': imported})
    model.change_boundary_conditions('A', 0, 3, 'dirichlet', 0, 'flux')
    imported[0] = 3
    assert_cold_column_current(model, imported)
    model.reset()
    seed = 2 - model.x
    seed[0] = 3
    assert_cold_column_current(model, seed)


def test_cold_bottom_dirichlet_pin_updates_current_flux_estimate():
    model = column(True)
    model.change_boundary_conditions('A', 0, 2, 'dirichlet', .5, 'dirichlet')
    assert model.A.concentration[-1, -1] == .5
    assert model.estimate_flux_at_bottom('A', -1, order=1) == pytest.approx(.084)


def test_load_initial_conditions_pins_current_profile_and_updates_reset_seed(tmp_path):
    model = column(True)
    profile = 4 - 2 * model.x
    np.savetxt(tmp_path / 'A.csv', np.column_stack((model.x, profile)), delimiter=',')
    model.load_initial_conditions(tmp_path)
    profile[0] = 2
    assert_cold_column_current(model, profile)
    assert not model.A._lu_cache and 'AL_lu' not in model.A
    model.step(H)
    before = model.get_state()
    with pytest.raises(RuntimeError, match='streaming model structure changed'):
        model.load_initial_conditions(tmp_path)
    assert_bits(model.get_state(), before)
    model.reset()
    assert_cold_column_current(model, profile)


@pytest.mark.parametrize('edit', ['total', 'alpha'])
def test_diagnostic_source_change_requires_reset(edit):
    model = carbonate(True, 'rk4', 6)
    model.step(H)
    if edit == 'total':
        model.diagnostics.HCO3['total'] = 'G'
    else:
        del model.diagnostics.HCO3['alpha']
    with pytest.raises(RuntimeError, match='streaming model structure changed'):
        model.step(H)
    assert model.step_index == 1 and model.current_time == H


def test_report_mappings_and_batch_amounts_are_read_only():
    model = Batch(1, H, N=2, streaming=True)
    model.add_species('A', 2)
    report = model.step(H)
    assert isinstance(report, StepReport)
    with pytest.raises(TypeError):
        report.top_flux['A'] = 1
    with pytest.raises(ValueError):
        report.inventory_end['A'][0] = 1
    model.set_state({'A': [3, 5]})
    assert_bits(report.inventory_end['A'], np.full(2, 2.))


@pytest.mark.parametrize('kind', ['column', 'batch'])
def test_streaming_memory_does_not_grow_with_step_count(kind):
    if kind == 'column':
        model = column(True, width=1 / 365)
    else:
        model = Batch(1, 1 / 365, 'rk4', N=9, streaming=True)
        model.add_species('A', 1)
        model.rates['r'] = 'A'
        model.dcdt['A'] = '-r'
        model.add_water_diagnostics()
    widths = [(1 / 365) / (1 + i) for i in range(9)]
    # Warm all dispatch paths before measuring the resident Python allocations.
    for i in range(20):
        model.step(widths[i % 9])
    tracemalloc.start()
    try:
        for i in range(12000):
            model.step(widths[i % 9])
            if i == 199:
                gc.collect()
                warm, _ = tracemalloc.get_traced_memory()
        gc.collect()
        finished, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    assert finished - warm <= 128 * 1024
    assert peak <= 1024 * 1024
    assert model.time.shape == (2,)
    assert_rolling_allocations(model)


def assert_rolling_allocations(model):
    for entries in (model.species, model.diagnostics):
        for entry in entries.values():
            for field in ('concentration', 'rates', 'alpha'):
                if field in entry:
                    assert entry[field].shape == (model.N, 2)
                    assert_bits(entry[field][:, 0], entry[field][:, 1])
    assert all(len(entry.get('_lu_cache', ())) <= 8 for entry in model.species.values())
    assert all(values.shape == (model.N, 2) for values in model.estimated_rates.values())


def test_rolling_window_matches_the_last_commit():
    model = carbonate(True, 'rk4')
    model.step(H)
    model.step(H / 2)
    assert_rolling_allocations(model)


def test_factor_cache_reuses_width_and_kind_and_evicts_lru(monkeypatch):
    model = column(True)
    builds = []
    original = desolver.factorize_transport_matrix

    def counted(AL):
        builds.append(AL)
        return original(AL)

    monkeypatch.setattr(desolver, 'factorize_transport_matrix', counted)
    widths = H, H / 2, H / 4, H / 8
    for kind in ('flux', 'total_flux', 'neumann', 'danckwerts'):
        model.change_boundary_conditions('A', None, 2, 'constant', -.009, kind)
        for width in widths:
            model.step(width)
    assert len(builds) == 8
    assert len(model.A._lu_cache) == 8
    model.change_boundary_conditions('A', None, 2.1, 'dirichlet', -.01, 'flux')
    model.step(H)
    assert len(builds) == 8  # Refresh the oldest key.
    model.step(H / 16)
    assert len(builds) == 9
    model.change_boundary_conditions('A', None, 1.9, 'constant', -.0105, 'neumann')
    model.step(H)
    assert len(builds) == 9
    model.step(H / 2)
    assert len(builds) == 10  # The second-oldest key was evicted instead.
    model.reset()
    model.step(H)
    assert len(builds) == 10


def test_material_change_retires_only_affected_species(monkeypatch):
    model = column(True)
    model.add_species(.7, 'B', .02, 1, 0, 'flux', 0, 'total_flux')
    builds = []
    original = desolver.factorize_transport_matrix
    monkeypatch.setattr(desolver, 'factorize_transport_matrix',
                        lambda matrix: (builds.append(matrix), original(matrix))[1])
    model.step(H)
    model.step(H / 2)
    for field in ('theta', 'D', 'w'):
        model.A[field] = np.broadcast_to(model.A[field], (model.N,)).copy()
        model.step(H)
        before = len(builds)
        model.A[field][0] *= 1.1
        model.step(H)
        assert len(builds) == before + 1
        assert len(model.A._lu_cache) == 1
        assert len(model.B._lu_cache) == 2


def test_cached_and_refactored_step_are_bitwise_and_failed_miss_is_atomic(monkeypatch):
    model = column(True)
    model.step(H)
    saved = model.get_state()
    cached = model.step(H)
    model.set_state(saved)
    model.template_AL_AR('A')
    assert_bits(model.step(H), cached)
    expected = model.get_state()
    factor = model.A.AL_lu

    def fail(_):
        raise RuntimeError('factor failure')

    with monkeypatch.context() as patch:
        patch.setattr(desolver, 'factorize_transport_matrix', fail)
        with pytest.raises(RuntimeError, match='factor failure'):
            model.step(H / 2)
    assert model.A.AL_lu is factor
    assert model.A.B is None
    assert len(model.A._lu_cache) == 1
    assert_bits(model.get_state(), expected)


def test_restore_discards_rhs_from_a_different_width_or_boundary():
    model = column(True, splitting='strang')
    model.dcdt['A'] = '-.5*A'
    model.step(H)
    saved = model.get_state()
    model.change_boundary_conditions('A', None, 1.9, 'dirichlet', .01, 'flux')
    expected = model.step(H / 2)
    model.change_boundary_conditions('A', None, 1.7, 'dirichlet', .02, 'total_flux')
    model.step(H / 4)
    model._build_transport_rhs('A')
    assert model.A.B is not None
    model.change_boundary_conditions('A', None, 1.9, 'dirichlet', .01, 'flux')
    model.set_state(saved)
    assert model.A.B is None
    assert_bits(model.step(H / 2), expected)


def forced_batch(method, N):
    model = Batch(1, H, method, N=N, streaming=True, rtol=1e-10, atol=1e-12)
    add_carbonate(model, henry=False)
    model.constants['DayFrac'] = 1.
    model.rates['source'] = '(k*A + 0.001*HCO3)*DayFrac'
    model.dcdt['DIC'] = 'source*(1+TIME)'
    return model


def apply_forcing(model, j):
    grid = (np.arange(6) if j is None else j) / 5
    pka = np.stack((6.3 + .3 * grid, np.zeros_like(grid) + 10.3), axis=-1)
    model.set_constants(k=.05 + .025 * grid, DayFrac=.7 + .2 * grid,
                        pKa={'DIC': pka}, pKw=14. + .1 * grid)
    model.set_state({'A': np.atleast_1d(1.1 + .3 * grid), 'DIC': np.atleast_1d(1.7 + .5 * grid),
                     'Bg': np.atleast_1d(-.9 - .1 * grid), 'G': np.atleast_1d(.7 + 0 * grid)})


@pytest.mark.parametrize('method', METHODS)
def test_import_and_forcing_refresh_live_diagnostics_without_recompilation(method, monkeypatch):
    model = forced_batch(method, 6)
    replicas = [forced_batch(method, 1) for _ in range(6)]
    for reactor in [model, *replicas]:
        reactor.step(H)
    ids = {key: id(values) for key, values in model._acid_base_bindings.items()}
    before = model.profiles['pH'].copy()
    with monkeypatch.context() as patch:
        for name in ('_compile_batched', '_compile_vectorized_function', '_compile_sequential_functions'):
            patch.setattr(model, name, lambda: pytest.fail('A numeric update recompiled the reaction'))
        patch.setattr(necompiler, 'NumExpr',
                      lambda *args, **kwargs: pytest.fail('A numeric update recompiled numexpr'))
        apply_forcing(model, None)
        assert not np.array_equal(model.profiles['pH'], before)
        imported_pH = model.profiles['pH']
        residual, _ = model.acid_base_system._charge_balance(imported_pH, model._acid_base_totals(None))
        np.testing.assert_allclose(residual, 0, atol=1e-12, rtol=0)
        hydrogen = 10 ** -imported_pH
        ka1 = 10 ** -(6.3 + .3 * np.arange(6) / 5)
        ka2 = 10 ** -10.3
        terms = np.array([hydrogen**2, ka1 * hydrogen, ka1 * ka2])
        for name, alpha in zip(('CO2aq', 'HCO3', 'CO3'), terms / terms.sum(axis=0)):
            np.testing.assert_allclose(model._acid_base_bindings['_pml_alpha_' + name],
                                       alpha, rtol=2e-14, atol=0)
        report = model.step(H / 2)
    for node, replica in enumerate(replicas):
        apply_forcing(replica, node)
        expected = replica.step(H / 2)
        np.testing.assert_allclose(report.reaction_amounts['DIC'][node],
                                   expected.reaction_amounts['DIC'][0], rtol=5e-8, atol=5e-9)
        np.testing.assert_allclose(model.profiles['pH'][node], replica.profiles['pH'][0], rtol=0, atol=1e-9)
    assert {key: id(values) for key, values in model._acid_base_bindings.items()} == ids
    assert_closure(report)


def test_step_uses_local_telemetry_maxima_across_strang_halves(monkeypatch):
    model = column(True, 'batched_stiff', 'strang')
    model.add_species(.5, 'B', 0, 1, None, None, None, None, int_transport=False)
    model.dcdt['B'] = '-B'
    results = iter(((9, -3.), (1, 0.), (2, -.1), (5, -.2)))

    def solve(initial, *args):
        attempts, endpoint = next(results)
        raw = initial.copy()
        raw[1] = endpoint
        return raw, rosenbrock._Work(max_node_attempts=attempts), 'ros3', None, None

    monkeypatch.setattr(model, '_solve_batched_reactions', solve)
    first, second = model.step(H), model.step(H)
    assert first.reaction_solver_stats.max_node_attempts == 9
    assert second.reaction_solver_stats.max_node_attempts == 5
    assert second.reaction_solver_stats.calls == 2
    assert model.reaction_solver_stats.max_node_attempts == 9
    assert second.clamp_counts.max_correction == pytest.approx(.2)
    assert model.clamp_count.max_correction == pytest.approx(3.)
    assert first.reaction_solver_stats.max_clip_correction == pytest.approx(3.)
    assert second.reaction_solver_stats.max_clip_correction == pytest.approx(.2)
    assert model.reaction_solver_stats.max_clip_correction == pytest.approx(3.)


def test_failed_step_then_retry_is_bitwise_with_live_param_memo():
    from porousmedialab import reaction_backend

    compiled = reaction_backend.available()
    bname = 'compiled' if compiled else 'numpy'

    def make():
        model = Column(1.0, 0.25, 1.0, 0.04, ode_method='batched_stiff',
                       reaction_backend=bname, streaming=True, negative_policy='raise')
        model.add_species(0.7, 'A', 0.02, np.linspace(1.0, 0.6, model.N),
                          0.0, 'flux', 0.0, 'flux')
        model.constants['k'] = 1.0
        model.dcdt['A'] = '-k'
        return model

    model = make()
    model.step(0.04)
    if not compiled:
        _, program, _ = model._batched_program()
        lowering = reaction_backend._lowering(model, program)
        reaction_backend._live_params(model, lowering, model._reaction_constants(), model.N)
    assert 'reaction_params' in model.dynamic_functions
    pre_fail_entry = model.dynamic_functions['reaction_params']
    checkpoint = model.get_state()

    # Force a NegativeConcentrationError; transaction rollback restores pre-step memo entry.
    model.set_constants(k=100.0)
    with pytest.raises(NegativeConcentrationError):
        model.step(0.04)
    assert model.dynamic_functions.get('reaction_params') is pre_fail_entry
    assert pickle.dumps(model.get_state()) == pickle.dumps(checkpoint)

    # Change constant and retry: must match a fresh model bitwise.
    model.set_constants(k=2.0)
    report = model.step(0.04)
    fresh = make()
    fresh.step(0.04)
    fresh.set_constants(k=2.0)
    fresh.dynamic_functions.pop('reaction_params', None)
    fresh_report = fresh.step(0.04)
    assert_bits(report, fresh_report)
    assert_bits(model.state, fresh.state)
    if not compiled:
        _, program, _ = model._batched_program()
        lowering = reaction_backend._lowering(model, program)
        p_live, g_live = reaction_backend._live_params(
            model, lowering, model._reaction_constants(), model.N)
        p_ref, g_ref = lowering.params(model._reaction_constants(), model.N)
        assert_bits(p_live, p_ref)
        assert_bits(g_live, g_ref)

