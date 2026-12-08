"""Concentration policies at the input, transport, equilibrium and commit boundaries."""

from dataclasses import FrozenInstanceError
import pickle
import re

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from tests.physics_helpers import assert_balance_matches_column_history

from porousmedialab import Batch, Calibrator, Column, NegativeConcentrationError, desolver
from porousmedialab.lab import ClampCount, Lab, NegativeConcentrationError as LabError
from porousmedialab.richardsmodel import ColumnWaterFlow

ADAPTIVE = ('scipy', 'scipy_sequential', 'batched_stiff')
METHODS = ('rk4', 'butcher5', *ADAPTIVE)


@pytest.mark.parametrize('maker', [Lab, Batch, lambda **kw: Column(1, 0.5, **kw)])
def test_t1_model_policy_and_tolerance(maker):
    model = maker(tend=1, dt=1, negative_policy='allow', negative_tol=1e-9)
    assert (model.negative_policy, model.negative_tol) == ('allow', 1e-9)
    for policy in ('clip', 'raise', 'allow'):
        model.negative_policy = policy
        assert model.negative_policy == policy
    for value in (None, 'Clip', True, 1):
        message = f"negative_policy must be 'clip', 'raise' or 'allow', got {value!r}"
        with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
            model.negative_policy = value
    for value in (None, 0, np.float32(0.5)):
        model.negative_tol = value
        assert model.negative_tol == value
        if value is not None:
            assert type(model.negative_tol) is float
    for value in (-1, float('nan'), float('inf'), True, np.True_, '1', np.timedelta64(1, 's')):
        message = f'negative_tol must be None or a finite non-negative number, got {value!r}'
        with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
            model.negative_tol = value
    assert (model.negative_policy, model.negative_tol) == ('allow', 0.5)


def test_t1_pre_480_pickle_defaults():
    model = Lab(1, 1)
    del model._negative_policy, model._negative_tol
    restored = pickle.loads(pickle.dumps(model))
    assert (restored.negative_policy, restored.negative_tol) == ('clip', None)
    assert restored.clamp_count == ClampCount()


@pytest.mark.parametrize('use_column', (False, True))
@pytest.mark.parametrize('name,alias,policy,signed', [
    ('A', None, None, False), ('Temperature', None, None, True),
    ('Temperature', False, None, True), ('A', True, None, True),
    ('A', 1, None, True), ('A', np.True_, 'allow', True),
    ('A', False, None, False), ('A', None, 'allow', True),
    ('A', None, 'clip', False), ('A', None, 'raise', False),
    ('Temperature', None, 'clip', False), ('Temperature', False, 'raise', False),
    ('A', False, 'allow', None), ('A', True, 'clip', None), ('A', 1, 'raise', None),
    ('A', None, 'Clip', None),
])
def test_t2_species_policy_fields(use_column, name, alias, policy, signed):
    if use_column:
        model = Column(1, 0.5, 1, 1)
        args = (1, name, 1, 1, 0, 'flux', 0, 'flux')
    else:
        model = Batch(1, 1, N=4)
        args = (name, 1)
    if signed is None:
        if policy == 'Clip':
            message = f"negative_policy must be None, 'clip', 'raise' or 'allow', got {policy!r}"
        else:
            message = (f'add_species({name!r}): allow_negative={alias!r} conflicts with '
                       f'negative_policy={policy!r}; pass negative_policy only')
        with pytest.raises(ValueError, match=f'^{re.escape(message)}$'):
            model.add_species(*args, allow_negative=alias, negative_policy=policy)
        assert not model.species and not model.profiles and not model.dcdt
    else:
        model.add_species(*args, allow_negative=alias, negative_policy=policy)
        assert model.species[name]['allow_negative'] is signed
        assert model.species[name]['negative_policy'] == policy


def _sink(method, *, model_options=None, species_options=None):
    batch = Batch(1, 0.25, ode_method=method, **(model_options or {}))
    batch.add_species('A', 0.5, **(species_options or {}))
    batch.rates['R'] = 'k'
    batch.constants['k'] = 1.5
    batch.dcdt['A'] = '-R'
    return batch


@pytest.mark.parametrize('method', METHODS)
def test_t3_explicit_clip_matches_default(method):
    implicit = _sink(method)
    explicit = _sink(method, model_options={'negative_policy': 'clip'})
    for model in (implicit, explicit):
        model.solve(verbose=False)
    assert implicit.A.concentration.tobytes() == explicit.A.concentration.tobytes()
    assert implicit.estimated_rates.R.tobytes() == explicit.estimated_rates.R.tobytes()
    assert implicit.clamp_count == explicit.clamp_count


@pytest.mark.parametrize('method', METHODS)
def test_t4_allow_alias_and_model_policy(method):
    models = [
        _sink(method, species_options={'allow_negative': True}),
        _sink(method, species_options={'negative_policy': 'allow'}),
        _sink(method, model_options={'negative_policy': 'allow'}),
    ]
    for model in models:
        model.solve(verbose=False)
        model._compile_vectorized_function()
    expected = models[0]
    assert expected.A.concentration[0, -1] < 0
    for model in models[1:]:
        assert_array_equal(model.A.concentration, expected.A.concentration)
        assert model.dynamic_functions.dydt_vectorized_str == expected.dynamic_functions.dydt_vectorized_str
        assert model._batched_program_key() == expected._batched_program_key()


def _monod(method, **options):
    model = Column(2, 0.05, 2, 0.01, ode_method=method, **options)
    model.add_species(0.8, 'O2', 1.0, 0.0, 0.3, 'dirichlet', 0.0, 'flux')
    model.add_species(0.8, 'OM', 0.0, 10.0, 10.0, 'dirichlet', 0.0, 'flux', int_transport=False)
    model.constants.update(V=10.0, Km=1e-3)
    model.rates['R'] = 'V*O2/(Km+O2)'
    model.dcdt.update(O2='-R', OM='-R')
    return model


def _assert_reconciled(model):
    counts = model.clamp_count
    stats = model.reaction_solver_stats
    assert stats.clipped_entries == counts.total + counts.floor_lifts + counts.ceiling_clips
    if counts.total and not counts.ceiling_clips:
        assert stats.max_clip_correction == counts.max_correction


@pytest.mark.parametrize('method', METHODS)
def test_t5_counter_matches_raw_monod_commits(method, monkeypatch):
    model = _monod(method)
    samples = []

    def spy(names, raw):
        samples.append(({name: row.copy() for name, row in zip(names, raw)},
                        {name: model.profiles[name].copy() for name in names}))

    if method in ADAPTIVE:
        clip = model._clip_reaction_concentrations

        def observe_clip(names, raw):
            spy(names, raw)
            return clip(names, raw)

        monkeypatch.setattr(model, '_clip_reaction_concentrations', observe_clip)
    else:
        integrate = desolver.ode_integrate

        def observe_explicit(*args, **kwargs):
            result = integrate(*args, **kwargs)
            spy(result[0], result[0].values())
            return result

        monkeypatch.setattr(desolver, 'ode_integrate', observe_explicit)

    model.solve(verbose=False)
    snapshot = model.clamp_count
    expected = _count_monod_entries(model, samples)
    assert snapshot.by_species == {name: count for name, count in expected[0].items() if count}
    assert snapshot.total == sum(expected[0].values())
    assert snapshot.beyond_tolerance == sum(expected[1].values()) > 0
    # The explicit schemes also overshoot O2 on this stiff fixture.
    assert (expected[1]['O2'] == 0) == (method in ADAPTIVE)
    if method == 'batched_stiff':
        _assert_reconciled(model)
    with pytest.raises(FrozenInstanceError):
        snapshot.total = 0
    snapshot.by_species.clear()
    assert model.clamp_count.total and model.clamp_count.by_species
    model.reset()
    assert model.clamp_count == ClampCount()
    samples.clear()
    model.solve(verbose=False)
    assert model.clamp_count.total == snapshot.total


def _count_monod_entries(model, samples):
    negative = dict.fromkeys(model.species, 0)
    beyond = dict.fromkeys(model.species, 0)
    for rows, refs in samples:
        for name, row in rows.items():
            scale = max(abs(row).max(), abs(refs[name]).max())
            negative[name] += sum(value < 0 for value in row)
            beyond[name] += sum(value < -(model.atol + model.rtol * scale) for value in row)
    return negative, beyond


def test_t5_counter_distinguishes_floor_lifts_and_signed_ceiling_clips():
    model = Batch(1, 1, N=4, ode_method='batched_stiff')
    model.add_species('A', [-1, 0, 2e16, -2e16])
    model.add_species('B', [-2e16, 0, 2e16, 1], negative_policy='allow')
    assert model.clamp_count == ClampCount()
    model.integrate_one_timestep(1)
    assert model.clamp_count == ClampCount(total=2, by_species={'A': 2}, beyond_tolerance=1,
                                           max_correction=2e16, floor_lifts=1, ceiling_clips=3)
    assert_array_equal(model.A.concentration[:, 1], [1e-16, 1e-16, 1e16, 1e-16])
    assert_array_equal(model.B.concentration[:, 1], [-1e16, 0, 1e16, 1])
    _assert_reconciled(model)
    model.negative_policy = 'allow'
    model.solve(verbose=False)
    assert model.clamp_count.total == model.clamp_count.floor_lifts == 0


@pytest.mark.parametrize('method', ADAPTIVE)
@pytest.mark.parametrize('splitting', ('lie', 'strang'))
def test_t6_zero_clamp_conserves_closed_column_inventory(method, splitting):
    model = Column(2, 0.25, 1, 0.1, ode_method=method, splitting=splitting, negative_policy='raise')
    for name, initial in [('A', 1 + model.x), ('B', 0.5 + model.x / 2)]:
        model.add_species(0.8, name, 1.0, initial, 0.0, 'flux', 0.0, 'flux')
    model.rates['R'] = 'A'
    model.dcdt.update(A='-R', B='R')
    model.solve(verbose=False)
    assert model.clamp_count == ClampCount()
    balance = model.mass_balance()
    assert balance.closes()
    for name in ('A', 'B'):
        assert balance[name].clamp == 0.
        assert_balance_matches_column_history(model, name, balance)
    inventory = model.inventory('A') + model.inventory('B')
    assert_allclose(inventory, inventory[0], rtol=1e-12, atol=0)


@pytest.mark.parametrize('method', METHODS)
def test_t7_reaction_rejects_before_history_and_counter_writes(method):
    model = _sink(method, model_options={'negative_policy': 'raise'})
    model.integrate_one_timestep(1)
    stats = model.reaction_solver_stats
    before = model.clamp_count
    rate_before = model.A.rates.copy()
    estimated_before = model.estimated_rates.R.copy()
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    assert (caught.value.stage, caught.value.species, caught.value.node, caught.value.time_index) == (
        'reaction', 'A', 0, 2)
    assert_array_equal(model.A.concentration[:, 2], 0)
    assert_array_equal(model.A.rates, rate_before)
    assert_array_equal(model.estimated_rates.R, estimated_before)
    assert model.clamp_count == before and model.reaction_solver_stats == stats


@pytest.mark.parametrize('method', METHODS)
def test_t7_unlimited_monod_rejects_a_reaction_stage(method):
    with pytest.raises(NegativeConcentrationError) as caught:
        _monod(method, negative_policy='raise').solve(verbose=False)
    assert caught.value.stage == 'reaction'
    if method in ADAPTIVE:
        assert (caught.value.species, caught.value.time_index) == ('OM', 101)
    else:
        assert caught.value.time_index == 1


@pytest.mark.parametrize('operator', ('henry', 'speciation'))
def test_t7_equilibrium_rejects_without_species_or_fraction_writes(operator):
    model = Batch(1, 1, negative_policy='raise')
    model.add_species('HA', 0, negative_policy='allow')
    model.add_species('A', 1)
    for name, value in (('HA', -3.0), ('A', 1.0)):
        model.species[name].concentration[0, 1] = value
    if operator == 'henry':
        model.add_partition_equilibrium('HA', 'A', 1.0)
        equilibrate = model.henry_equilibrium_integrate
    else:
        model.add_acid(['HA', 'A'], [7.0])
        model.create_acid_base_system()
        model.species['pH'].concentration[0, 1] = 7.0
        equilibrate = model.acid_base_update_concentrations
    with pytest.raises(NegativeConcentrationError) as caught:
        equilibrate(1)
    assert (caught.value.stage, caught.value.species, caught.value.time_index) == ('equilibrium', 'A', 1)
    assert (model.HA.concentration[0, 1], model.A.concentration[0, 1], model.A.alpha[0, 1]) == (-3, 1, 0)


@pytest.mark.parametrize('source,node,step', [('initial', 1, 0), ('boundary', 0, 0),
                                             ('change_boundary', 4, 1), ('change_profile', 2, 1),
                                             ('direct_boundary', 0, 2)])
def test_t7_user_inputs_and_direct_boundary_assignment(source, node, step):
    model = Column(2, 0.5, 2, 1, negative_policy='raise')
    initial = [1, -1, 1, 1, 1] if source == 'initial' else 1
    model.add_species(1, 'A', 1, initial, -1 if source == 'boundary' else 1, 'constant', 0, 'flux')
    with pytest.raises(NegativeConcentrationError) as caught:
        _exercise_column_input(model, source, step)
    stage = 'transport' if source == 'direct_boundary' else 'input'
    assert (caught.value.stage, caught.value.species, caught.value.node, caught.value.time_index) == (
        stage, 'A', node, step)
    if step:
        assert_array_equal(model.A.concentration[:, step], 0)
    if source == 'change_boundary':
        assert model.A.bc_bot_type == 'flux'


def _exercise_column_input(model, source, step):
    if source == 'change_boundary':
        model.change_boundary_conditions('A', step, 1, 'constant', -1, 'dirichlet')
    elif source == 'change_profile':
        model.change_concentration_profile('A', step, [1, 1, -1, 1, 1])
    elif source == 'direct_boundary':
        model.integrate_one_timestep(1)
        model.A.bc_top_value = -1
        model.integrate_one_timestep(step)
    else:
        model.pre_run_methods()


def _pulse(dt, w, tol):
    model = Column(5, 0.1, 1, dt, w=w, negative_policy='raise', negative_tol=tol)
    initial = np.zeros(model.N)
    initial[20:25] = 1.0
    model.add_species(1, 'A', 1.0, initial, 0.0, 'dirichlet', 0.0, 'flux')
    return model


def test_t7_peclet_10_detects_transport_before_history_writes():
    with pytest.warns(desolver.TransportStabilityWarning):
        model = _pulse(0.01, 100, None)
    model.add_species(1, 'Inert', 0.0, 2.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    with pytest.raises(NegativeConcentrationError) as caught:
        model.solve(verbose=False)
    assert (caught.value.stage, caught.value.species, caught.value.time_index) == ('transport', 'A', 1)
    assert caught.value.value < -0.5
    assert_array_equal(model.A.concentration[:, 1], 0)
    assert_array_equal(model.Inert.concentration[:, 1], 0)


def test_t7_water_flow_checks_a_direct_pin_before_history_write():
    model = Column(1, 0.5, 2, 1, negative_policy='raise')
    model.add_species(0.5, 'A', 0.01, 1, 1, 'dirichlet', 0, 'flux')
    faces = np.array([0, 0.25, 0.75, 1])
    storage = np.full((model.N, model.time.size), 0.5)
    flow = ColumnWaterFlow(model.x, faces, np.diff(faces), model.time, storage, storage,
                           np.zeros((model.N + 1, model.time.size - 1)))
    model.set_water_flow(flow, species='A')
    model.integrate_one_timestep(1)
    model.A.bc_top_value = -1
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    assert (caught.value.stage, caught.value.node, caught.value.time_index) == ('transport', 0, 2)
    assert_array_equal(model.A.concentration[:, 2], 0)


def _redox(method, atol, dt, **options):
    model = Column(2, 0.05, 3.0, dt, ode_method=method, atol=atol, **options)
    model.add_species(0.8, 'O2', 1.0, 0.0, 0.3, 'dirichlet', 0.0, 'flux')
    model.add_species(0.8, 'NO3', 1.0, 0.0, 0.05, 'dirichlet', 0.0, 'flux')
    model.add_species(0.2, 'OM', 0, 5, 5, 'dirichlet', 0, 'flux', int_transport=False)
    model.constants.update(V=20.0, Km=1e-3, Kn=1e-3, KOM=0.5, Ki=1e-3)
    model.rates.update(R1='V*O2/(Km+O2)*OM/(KOM+OM)', R2='V*NO3/(Kn+NO3)*Ki/(Ki+O2)*OM/(KOM+OM)')
    model.dcdt.update(O2='-R1', NO3='-0.8*R2', OM='-0.25*(R1+R2)')
    return model


@pytest.mark.parametrize('method', ADAPTIVE)
@pytest.mark.parametrize('atol', (1e-6, 1e-9))
@pytest.mark.parametrize('dt', (0.01, 0.1))
def test_t8_default_tolerance_accepts_well_posed_redox(method, atol, dt):
    model = _redox(method, atol, dt, negative_policy='raise')
    model.solve(verbose=False)
    assert model.clamp_count == ClampCount()
    assert (model.O2.concentration < 0).any()


def test_t8_zero_tolerance_rejects_small_monod_and_cn_negatives():
    model = Batch(1, 0.02, negative_policy='raise', negative_tol=0.0)
    model.add_species('O2', 0.1)
    model.rates['R'] = '20*O2/(0.001+O2)'
    model.dcdt['O2'] = '-R'
    with pytest.raises(NegativeConcentrationError, match='reaction stage'):
        model.solve(verbose=False)
    tolerant = _pulse(0.1, 0, None)
    tolerant.solve(verbose=False)
    assert tolerant.A.concentration.min() < 0
    with pytest.raises(NegativeConcentrationError) as caught:
        _pulse(0.1, 0, 0.0).solve(verbose=False)
    assert (caught.value.stage, caught.value.node, caught.value.time_index) == ('transport', 19, 2)
    assert str(caught.value) == (
        "'A' = -0.000480924 at node 19 (x = 1.9) in the transport stage of step 2 (t = 0.2) "
        "is below -0 (negative_policy='raise'; 2 entries below tolerance). Reduce dt or dx, "
        "check initial and boundary values, or set negative_policy='allow' for a signed variable.")


def _signed_bg(mode, sign):
    model = Column(2, 0.05, 1, 0.01, ode_method='batched_stiff', negative_policy='raise')
    policy = 'allow' if mode == 'explicit' else None
    model.add_species(0.8, 'Bg', 1.0, sign * 0.5, sign * 0.2, 'dirichlet', 0.0, 'flux',
                      negative_policy=policy)
    if mode == 'background':
        model.add_background_charge('Bg')
    model.add_species(0.8, 'O2', 1.0, 0.0, 0.3, 'dirichlet', 0.0, 'flux')
    model.rates['R'] = 'O2'
    model.dcdt['O2'] = '-R'
    return model


@pytest.mark.parametrize('mode', ('explicit', 'background'))
def test_t9_signed_tracer_is_sign_symmetric_under_global_raise(mode):
    negative, positive = (_signed_bg(mode, sign) for sign in (-1, 1))
    for model in (negative, positive):
        model.solve(verbose=False)
    assert negative.Bg.concentration.tobytes() == (-positive.Bg.concentration).tobytes()


def test_t9_unmarked_signed_tracer_fails_at_initial_input():
    model = _signed_bg(None, -1)
    with pytest.raises(NegativeConcentrationError) as caught:
        model.solve(verbose=False)
    assert (caught.value.stage, caught.value.species, caught.value.node) == ('input', 'Bg', 1)


@pytest.mark.parametrize('policy', ('clip', 'raise'))
def test_t9_background_charge_keeps_explicit_species_policy(policy):
    model = Batch(1, 1)
    model.add_species('Bg', 1, negative_policy=policy)
    model.add_background_charge('Bg')
    assert model.Bg.negative_policy == policy and model.Bg.allow_negative is False


@pytest.mark.parametrize('model_policy,override', [('raise', 'clip'), ('clip', 'raise'), ('allow', None)])
def test_t10_species_policy_overrides_model(model_policy, override):
    model = _sink('rk4', model_options={'negative_policy': model_policy},
                  species_options={'negative_policy': override})
    model.add_species('Signed', -2, negative_policy='allow')
    if override == 'raise':
        with pytest.raises(NegativeConcentrationError, match="'A' .* reaction stage"):
            model.solve(verbose=False)
        assert model.clamp_count == ClampCount()
    else:
        model.solve(verbose=False)
        assert_array_equal(model.Signed.concentration, -2)
        assert (model.A.concentration[0, -1] == 0) == (override == 'clip')
        assert model.clamp_count.by_species == ({'A': 3} if override == 'clip' else {})


@pytest.mark.parametrize('method', ('scipy', 'scipy_sequential', 'batched_stiff'))
def test_t10_editing_legacy_signed_flag_updates_next_adaptive_rhs(method):
    model = Batch(2, 1, ode_method=method)
    model.add_species('A', -1)
    model.add_species('B', 0)
    model.rates['R'] = 'abs(A)'
    model.dcdt['B'] = 'R'
    model.integrate_one_timestep(1)
    model.A.allow_negative = True
    model.profiles.A[:] = -1
    model.integrate_one_timestep(2)
    assert_allclose(model.B.concentration[0, 2] - model.B.concentration[0, 1], 1, rtol=1e-12)


def test_t11_solver_owned_ph_can_be_negative_under_raise():
    model = Batch(1, 0.25, negative_policy='raise')
    model.add_species('AcidAnion', 2.0)
    model.add_ion('AcidAnion', -1)
    model.solve(verbose=False)
    assert_allclose(model.species['pH'].concentration, -np.log10(2), atol=1e-8)
    assert model.clamp_count == ClampCount()


def test_t12_error_pickles_all_fields_and_uses_registration_then_node_order():
    model = Batch(1, 1, N=4, negative_policy='raise', negative_tol=0)
    model.add_species('Z', [0, -2, -2, 1])
    model.add_species('A', [-2, 0, -1, 1])
    with pytest.raises(NegativeConcentrationError) as caught:
        model.solve(verbose=False)
    error = caught.value
    restored = pickle.loads(pickle.dumps(error))
    assert type(restored) is NegativeConcentrationError is LabError
    assert isinstance(restored, ValueError)
    assert vars(restored) == vars(error) == dict(species='Z', node=1, value=-2.0, stage='input',
                                                time_index=0, time=0.0, tolerance=0.0, entries=4)
    assert str(restored) == str(error)


def test_t13_calibrator_penalizes_negative_trial():
    model = _sink('scipy', model_options={'negative_policy': 'raise'})
    calibrator = Calibrator(model)
    calibrator.add_parameter('k', 0.0, 4.0)
    calibrator.add_measurement('A', [0.5, 0.4], [0.0, 1.0])
    assert calibrator.min_function([3.0]) == 1e20


@pytest.mark.parametrize('method', METHODS)
def test_temperature_alias_remains_signed_before_a_strict_batch_failure(method):
    model = Batch(1.0, 0.1, ode_method=method, negative_policy='raise')
    model.add_species('Temperature', 1.0)
    model.add_species('A', 5.0)
    model.rates['R'] = '10'
    model.dcdt.update(Temperature='-R', A='-R')
    with pytest.raises(NegativeConcentrationError) as caught:
        model.solve(verbose=False)
    assert (caught.value.stage, caught.value.species, caught.value.time_index) == ('reaction', 'A', 6)
    assert_allclose(model.Temperature.concentration[0, 5], -4, atol=1e-12)


@pytest.mark.parametrize('policy', ('clip', 'raise'))
def test_t14_batch_one_of_four_cells_goes_negative(policy):
    model = Batch(1, 1, N=4, ode_method='batched_stiff', negative_policy=policy)
    model.add_species('A', [1., 1., 1., 1.])
    model.constants['k'] = np.array([0.0, 0.1, 2.0, 0.3])
    model.dcdt['A'] = '-k'
    if policy == 'raise':
        with pytest.raises(NegativeConcentrationError) as caught:
            model.solve(verbose=False)
        assert (caught.value.node, caught.value.entries) == (2, 1)
        assert model.reaction_solver_stats is None
        assert_array_equal(model.A.concentration[:, 1], 0)
    else:
        model.solve(verbose=False)
        assert_allclose(model.A.concentration[:, 1], [1, 0.9, 1e-16, 0.7])
        assert model.clamp_count.by_species == {'A': 1}
        _assert_reconciled(model)


def test_policy_change_between_batched_steps_takes_effect():
    def build_column(model_policy, a_policy, c_allow, initial=None):
        col = Column(1.0, 0.25, 0.5, 0.05, ode_method='batched_stiff',
                     streaming=True, negative_policy=model_policy)
        vals = {'A': 0.5, 'B': 0.5, 'C': 0.5} if initial is None else initial
        col.add_species(0.7, 'A', 0.0, vals['A'], 0.0, 'flux', 0.0, 'flux',
                        int_transport=False, negative_policy=a_policy)
        col.add_species(0.7, 'B', 0.0, vals['B'], 0.0, 'flux', 0.0, 'flux',
                        int_transport=False)
        col.add_species(0.7, 'C', 0.0, vals['C'], 0.0, 'flux', 0.0, 'flux',
                        int_transport=False, allow_negative=c_allow)
        col.dcdt['A'] = '-30.0'
        col.dcdt['B'] = '-30.0'
        col.dcdt['C'] = '-30.0'
        return col

    col = build_column('clip', 'clip', True)
    r1 = col.step(0.05)
    assert dict(col._batched_program_key()[0]) == {'A': False, 'B': False, 'C': True}
    assert_allclose(col.state['A'], 1e-16, atol=1e-16)
    assert_allclose(col.state['B'], 1e-16, atol=1e-16)
    assert np.all(col.state['C'] < -0.5)
    assert r1.clamp_counts.by_species == {'A': col.N, 'B': col.N}

    # Switch model negative_policy and toggle C's allow_negative between steps.
    post_step1 = {name: col.state[name].copy() for name in ('A', 'B', 'C')}
    col.negative_policy = 'allow'
    col.species['C']['allow_negative'] = False
    col.species['C']['negative_policy'] = 'clip'
    assert dict(col._batched_program_key()[0]) == {'A': False, 'B': True, 'C': False}

    r2 = col.step(0.05)
    fresh = build_column('allow', 'clip', False, initial=post_step1)
    fresh.species['C']['negative_policy'] = 'clip'
    r_fresh = fresh.step(0.05)

    assert dict(col._batched_program_key()[0]) == {'A': False, 'B': True, 'C': False}
    assert_allclose(col.state['A'], 1e-16, atol=1e-16)
    assert np.all(col.state['B'] < -0.5)
    assert_allclose(col.state['C'], 1e-16, atol=1e-16)
    assert r2.clamp_counts.by_species == r_fresh.clamp_counts.by_species == {'A': col.N, 'C': col.N}
    for name in ('A', 'B', 'C'):
        assert col.state[name].tobytes() == fresh.state[name].tobytes()
        assert np.asarray(r2.reaction_amounts[name]).tobytes() == np.asarray(r_fresh.reaction_amounts[name]).tobytes()
        assert np.asarray(r2.clamp_amounts[name]).tobytes() == np.asarray(r_fresh.clamp_amounts[name]).tobytes()

    # Switching model negative_policy to 'raise' must take effect on B (inherits model policy).
    col.negative_policy = 'raise'
    assert dict(col._batched_program_key()[0]) == {'A': False, 'B': False, 'C': False}
    with pytest.raises(NegativeConcentrationError) as caught:
        col.step(0.05)
    assert caught.value.species == 'B'

