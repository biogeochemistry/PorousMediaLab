"""Concentration policies at the input, transport, equilibrium and commit boundaries."""

from dataclasses import FrozenInstanceError
import pickle
import re

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from tests.physics_helpers import assert_balance_matches_column_history

from porousmedialab import Batch, Calibrator, Column, NegativeConcentrationError, desolver
from porousmedialab.desolver import InvalidBoundaryConditionError
from porousmedialab.lab import ClampCount, Lab, NegativeConcentrationError as LabError, _HELD_ROUND_OFF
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


def test_t5_counter_counts_signed_ceiling_clips_and_no_floor_lifts():
    model = Batch(1, 1, N=4, ode_method='batched_stiff')
    model.add_species('A', [-1, 0, 2e16, -2e16])
    model.add_species('B', [-2e16, 0, 2e16, 1], negative_policy='allow')
    assert model.clamp_count == ClampCount()
    model.integrate_one_timestep(1)
    assert model.clamp_count == ClampCount(total=2, by_species={'A': 2}, beyond_tolerance=1,
                                           max_correction=2e16, floor_lifts=0, ceiling_clips=3)
    assert_array_equal(model.A.concentration[:, 1], [1e-75, 0, 1e16, 1e-75])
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
        assert_allclose(model.A.concentration[:, 1], [1, 0.9, 1e-75, 0.7])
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
    assert dict(col._batched_program_key()[0]) == {'A': 'clip', 'B': 'clip', 'C': 'allow'}
    assert_array_equal(col.state['A'], 1e-75)
    assert_array_equal(col.state['B'], 1e-75)
    assert np.all(col.state['C'] < -0.5)
    assert r1.clamp_counts.by_species == {'A': col.N, 'B': col.N}

    # Switch model negative_policy and toggle C's allow_negative between steps.
    post_step1 = {name: col.state[name].copy() for name in ('A', 'B', 'C')}
    col.negative_policy = 'allow'
    col.species['C']['allow_negative'] = False
    col.species['C']['negative_policy'] = 'clip'
    assert dict(col._batched_program_key()[0]) == {'A': 'clip', 'B': 'allow', 'C': 'clip'}

    r2 = col.step(0.05)
    fresh = build_column('allow', 'clip', False, initial=post_step1)
    fresh.species['C']['negative_policy'] = 'clip'
    r_fresh = fresh.step(0.05)

    assert dict(col._batched_program_key()[0]) == {'A': 'clip', 'B': 'allow', 'C': 'clip'}
    assert_array_equal(col.state['A'], 1e-75)
    assert np.all(col.state['B'] < -0.5)
    assert_array_equal(col.state['C'], 1e-75)
    assert r2.clamp_counts.by_species == r_fresh.clamp_counts.by_species == {'A': col.N, 'C': col.N}
    for name in ('A', 'B', 'C'):
        assert col.state[name].tobytes() == fresh.state[name].tobytes()
        assert np.asarray(r2.reaction_amounts[name]).tobytes() == np.asarray(r_fresh.reaction_amounts[name]).tobytes()
        assert np.asarray(r2.clamp_amounts[name]).tobytes() == np.asarray(r_fresh.clamp_amounts[name]).tobytes()

    # Switching model negative_policy to 'raise' must take effect on B (inherits model policy).
    col.negative_policy = 'raise'
    assert dict(col._batched_program_key()[0]) == {'A': 'clip', 'B': 'raise', 'C': 'clip'}
    with pytest.raises(NegativeConcentrationError) as caught:
        col.step(0.05)
    assert caught.value.species == 'B'


def _mineral_band(maker, method):
    # The amount left when M runs out is solver error and differs from cell to cell.
    # ROS3 solves each cell alone and few of them end far enough below zero.
    amounts = np.linspace(0.02, 0.03, 201 if method == 'batched_stiff' else 21)
    if maker is Batch:
        model = Batch(0.3, 0.1, N=amounts.size, ode_method=method, negative_policy='raise')
        model.add_species('Ca', 0.5)
        model.add_species('M', amounts)
    else:
        model = Column((amounts.size - 1) * 0.1, 0.1, 0.3, 0.1, ode_method=method, negative_policy='raise')
        model.add_species(1, 'Ca', 1e-2, 0.5, 0, 'flux', 0, 'flux')
        model.add_species(1, 'M', 1e-2, amounts, 0, 'flux', 0, 'flux')
    model.constants.update(K=0.5, Km=1e-9, k=1e8)
    model.rates.update(uptake='Ca/(Km+Ca)', dissolution='k*M*(K-Ca)')
    model.dcdt.update(Ca='dissolution-uptake', M='-dissolution')
    return model


@pytest.mark.usefixtures('older_checks_alone')
@pytest.mark.parametrize('method', ('batched_stiff', 'scipy'))
@pytest.mark.parametrize('maker', (Batch, Column))
def test_t15_an_accepted_deficit_does_not_stop_a_later_step(maker, method):
    model = _mineral_band(maker, method)
    model.solve(verbose=False)
    lowest = model.M.concentration.min(axis=0)
    assert lowest[1] < -1.1e-6  # below the limit of the later steps
    assert (lowest[2:] >= lowest[1] * (1 + 1e-9)).all()


def _emptied_cells(method):
    """Two cells end step 1 at -5e-4 and -1e-4, inside the limit of that step (1e-3)."""
    model = Batch(3, 1, N=2, ode_method=method, negative_policy='raise')
    model.add_species('A', 1.0)
    model.add_species('First', [1.0005, 1.0001])
    model.add_species('Later', [0.0, 1e-4])
    model.constants.update(first=1.0, later=0.0)
    model.rates['R'] = 'first*First + later*Later'
    model.dcdt['A'] = '-R'
    model.integrate_one_timestep(1)
    assert_allclose(model.A.concentration[:, 1], [-5e-4, -1e-4], rtol=1e-6)
    model.set_constants({'first': 0.0})
    return model


@pytest.mark.parametrize('method', METHODS)
def test_t15_a_value_that_falls_further_stops_in_that_step(method):
    model = _emptied_cells(method)
    model.integrate_one_timestep(2)
    model.set_constants({'later': 1.0})
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(3)
    # Cell 0 is lower, but only cell 1 falls.
    assert (caught.value.node, caught.value.time_index, caught.value.entries) == (1, 3, 1)


@pytest.mark.parametrize('tol,expected_entries', ((0.0, 2), (2e-4, 1)))
def test_t15_an_explicit_tolerance_stays_a_fixed_threshold(tol, expected_entries):
    model = _emptied_cells('batched_stiff')
    model.negative_tol = tol
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    assert (caught.value.node, caught.value.tolerance, caught.value.entries) == (0, tol, expected_entries)


def test_t15_a_small_reaction_drop_stops_above_held_round_off():
    def run(k):
        model = Batch(2, 1, ode_method='rk4', negative_policy='raise')
        model.add_species('A', 1.0)
        model.constants['k'] = 1.0005
        model.dcdt['A'] = '-k'
        model.integrate_one_timestep(1)
        model.set_constants(k=k)
        model.integrate_one_timestep(2)
        return model

    # 2.5e-13 is 5e-10 relative to -5e-4 (inside _HELD_ROUND_OFF = 1 + 1e-9); 1e-12 is 2e-9 relative.
    run(2.5e-13)
    with pytest.raises(NegativeConcentrationError) as caught:
        run(1e-12)
    assert (caught.value.stage, caught.value.time_index, caught.value.entries) == ('reaction', 2, 1)


def test_t15_equilibrated_henry_pair_round_off_does_not_stop():
    model = Column(2.0, 0.01, 0.2, 0.1, ode_method='batched_stiff', negative_policy='raise')
    profile = np.linspace(-4e-4, -1e-4, model.N)
    model.add_species(1.0, 'A', init_conc=1.0, mobile=False)
    model.add_species(1.0, 'Gas', init_conc=1.0 / 3.0, mobile=False)
    model.add_partition_equilibrium('A', 'Gas', 3.0)
    model.pre_run_methods()
    model.species['A']['concentration'][:, 1] = profile
    model.species['Gas']['concentration'][:, 1] = profile / 3.0
    model.profiles['A'] = model.species['A']['concentration'][:, 1]
    model.profiles['Gas'] = model.species['Gas']['concentration'][:, 1]
    model.henry_equilibrium_integrate(1)
    assert_allclose(model.profiles['A'], profile, rtol=1e-12)


def test_t15_round_off_of_transport_does_not_stop_an_even_deficit():
    model = Column(1, 0.01, 0.3, 0.1, ode_method='batched_stiff', negative_policy='raise')
    names = [f'A{D}' for D in range(5, 25)]
    for D, name in enumerate(names, 5):
        model.add_species(1, name, D, 1.0, 0, 'flux', 0, 'flux')
        model.dcdt[name] = '-R'
    model.constants['k'] = 10.005
    model.rates['R'] = 'k'
    model.integrate_one_timestep(1)
    model.set_constants(k=0.0)
    model.integrate_one_timestep(2)
    lowest = np.array([model.species[name].concentration.min(axis=0) for name in names])
    assert_allclose(lowest[:, 1:3], -5e-4, rtol=1e-6)
    assert (lowest[:, 2] < lowest[:, 1]).any()


def _emptied_column(left, D=0.02, *, water_flow=False, time_weight=1.0):
    """Step 1 empties a column except for ``left`` ({cell: value}). Its limit is 1e-3."""
    model = Column(2, 0.1, 1, 0.1, ode_method='batched_stiff', negative_policy='raise',
                   time_weight=0.5 if water_flow else time_weight)
    model.add_species(1, 'A', D, 1.0, 0, 'flux', 0, 'flux')
    if water_flow:
        _still_water(model)
    k = np.full(model.N, 10.0)
    k[list(left)] -= np.array(list(left.values())) / 0.1
    model.constants['k'] = k
    model.rates['R'] = 'k'
    model.dcdt['A'] = '-R'
    model.integrate_one_timestep(1)
    assert_allclose(model.A.concentration[list(left), 1], list(left.values()), rtol=1e-6)
    model.set_constants(k=0.0)
    return model


def _still_water(model):
    faces = np.r_[model.x[0], (model.x[:-1] + model.x[1:]) / 2, model.x[-1]]
    storage = np.full((model.N, model.time.size), 0.5)
    flow = ColumnWaterFlow(model.x, faces, np.diff(faces), model.time, storage, storage,
                           np.zeros((model.N + 1, model.time.size - 1)))
    model.set_water_flow(flow, species='A')


def _moving_water(model, q, *, initial_storage=0.4, theta_ratio=0.9, advection='central'):
    faces = np.r_[model.x[0], (model.x[:-1] + model.x[1:]) / 2, model.x[-1]]
    volume = np.diff(faces)
    q_arr = np.broadcast_to(q, (model.N + 1, model.time.size - 1)).copy()
    changes = np.diff(model.time) * (q_arr[:-1] - q_arr[1:]) / volume[:, None]
    storage = np.c_[np.broadcast_to(initial_storage, volume.shape),
                    np.asarray(initial_storage)[..., None] + np.cumsum(changes, axis=1)]
    flow = ColumnWaterFlow(model.x.copy(), faces, volume, model.time.copy(),
                           theta_ratio * storage, storage, q_arr)
    model.set_water_flow(flow, species='A', advection=advection)


@pytest.mark.parametrize('water_flow', (False, True))
@pytest.mark.parametrize('top,left', (((0.05, 'dirichlet'), {1: -5e-4}), ((0, 'flux'), {1: -5e-4, 20: -1e-4})),
                         ids=('healing', 'staying'))
def test_t15_a_new_deficit_far_from_an_accepted_one_stops_in_that_step(top, left, water_flow):
    model = _emptied_column(left, water_flow=water_flow)
    model.change_boundary_conditions('A', 2, *top, -1e-4, 'flux')
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    assert (caught.value.stage, caught.value.node, caught.value.time_index) == ('transport', 20, 2)
    assert caught.value.value > -5e-4  # less deep than the accepted one


def test_t15_an_undershoot_far_from_an_accepted_deficit_stops_in_that_step():
    # Crank-Nicolson with D * dt / dx**2 = 5 makes a peak negative.
    model = _emptied_column({1: -5e-4, 12: 1e-3}, D=0.5, time_weight=0.5)
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    assert (caught.value.stage, caught.value.node) == ('transport', 12)
    assert caught.value.value > -5e-4


@pytest.mark.parametrize('water_flow', (False, True))
def test_t15_an_accepted_deficit_may_spread_in_transport(water_flow):
    model = _emptied_column({5: -5e-4}, water_flow=water_flow)
    # The outflow at the other end takes less than the limit in each step.
    model.change_boundary_conditions('A', 2, 0, 'flux', -2e-7, 'flux')
    for i in range(2, 11):
        model.integrate_one_timestep(i)
    A = model.A.concentration
    assert (A[[4, 6], 2] < -5e-5).all()  # limit of step 2: 1.5e-6
    assert A[-1, 10] < -1.3e-6  # limit of step 10: 1.1e-6


def test_t15_the_lowest_value_of_a_profile_stops_when_transport_lowers_it():
    model = _emptied_column({20: -5e-4}, D=1e-6)
    model.change_boundary_conditions('A', 2, 0, 'flux', -4e-7, 'flux')
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    assert (caught.value.stage, caught.value.node, caught.value.entries) == ('transport', 20, 1)


def _column_with_fixed_end(end, levels, reaction, outflow, D=0.5, *, cell=None, henry=True, water_flow=False,
                           splitting='lie', time_weight=1.0, streaming=False, negative_policy='raise'):
    """Reactions use A up and add ``reaction`` in one cell. Only an equilibrium species keeps it at the fixed end."""
    model = Column(0.5, 0.1, 0.5, 0.1, ode_method='batched_stiff', negative_policy=negative_policy,
                   splitting=splitting, time_weight=0.5 if water_flow else time_weight, streaming=streaming)
    if end == 'top':
        init = np.linspace(0, 1, model.N)
        bc = (levels[0], 'dirichlet', -outflow, 'flux')
        default_cell = 0
    else:
        init = np.linspace(1, 0, model.N)
        bc = (-outflow, 'flux', levels[0], 'dirichlet')
        default_cell = model.N - 1
    model.add_species(1, 'A', D, init, *bc)
    if levels[0] != levels[-1]:
        # The value changes in step 2.
        model.set_boundary('A', **{end: ('dirichlet', ([0.0, 0.1, 0.2, 1.0], [levels[0], *levels, levels[1]]))})
    if henry:
        model.add_species(1, 'Gas', init_conc=0.0, mobile=False)
        model.add_partition_equilibrium('A', 'Gas', 1e6)  # almost everything stays in A
    if water_flow:
        _still_water(model)
    source = np.zeros(model.N)
    source[default_cell if cell is None else cell] = reaction / (0.05 if splitting == 'strang' else 0.1)
    model.constants.update(k=400.0, source=source)
    model.rates['R'] = 'k*A'
    model.dcdt['A'] = 'source - R'
    return model


def _reaction_starts_in_step_2(model):
    """The inputs of step 2 are checked while A is still large."""
    advance = (lambda i: model.step(0.1)) if model.streaming else model.integrate_one_timestep
    reaction = {name: model.constants[name] for name in ('k', 'source')}
    model.set_constants(k=0.0, source=0.0)
    advance(1)
    model.set_constants(reaction)
    advance(2)


@pytest.mark.parametrize('end,splitting,water_flow', (
    ('top', 'lie', False), ('top', 'lie', True), ('top', 'strang', False),
    ('bottom', 'lie', False), ('bottom', 'lie', True),
))
def test_t15_a_deficit_that_a_fixed_end_removes_does_not_hide_a_new_one(end, splitting, water_flow):
    # The reaction leaves -4e-4 at the fixed end. Transport starts from 0 there, and the outflow makes a new deficit.
    model = _column_with_fixed_end(end, (0.0,), -4e-4, 2e-5, splitting=splitting, water_flow=water_flow)
    step = 1 if splitting == 'strang' else 2  # with 'strang', transport follows the first half reaction
    outflow_node = model.N - 1 if end == 'top' else 0
    with pytest.raises(NegativeConcentrationError) as caught:
        for i in range(1, 4):
            model.integrate_one_timestep(i)
    assert (caught.value.stage, caught.value.node, caught.value.time_index) == ('transport', outflow_node, step)
    assert -4e-4 < caught.value.value < -5 * caught.value.tolerance


@pytest.mark.parametrize('end,water_flow,exchange', (
    ('top', False, False), ('bottom', False, False),
    ('top', True, False), ('bottom', True, False),
    ('top', False, True),
))
def test_t15_a_negative_fixed_value_stops_when_the_limit_falls_below_it(end, water_flow, exchange):
    def make(policy):
        model = Column(0.5, 0.1, 0.5, 0.1, ode_method='batched_stiff', negative_policy=policy,
                       time_weight=0.5 if water_flow else 1.0)
        bc = (-5e-4, 'dirichlet', 0, 'flux') if end == 'top' else (0, 'flux', -5e-4, 'dirichlet')
        model.add_species(1, 'A', 0.05, 1.0, *bc)
        if water_flow:
            _still_water(model)
        if exchange:
            model.add_nonlocal_exchange('A', 1.0)  # with the fixed value at the top
        model.constants['k'] = 200.0
        model.rates['R'] = 'k*A'
        model.dcdt['A'] = '-R'
        return model

    model = make('raise')
    model.integrate_one_timestep(1)  # passes while A starts at 1.0 (limit ~1e-3)
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    ref = make('allow')
    ref.integrate_one_timestep(1)
    ref.transport_integrate(2)
    expected_entries = int((ref.A.concentration[:, 2] < -caught.value.tolerance).sum())
    expected_node = 0 if end == 'top' else model.N - 1
    assert (caught.value.stage, caught.value.node, caught.value.time_index, caught.value.entries) == (
        'transport', expected_node, 2, expected_entries,
    )
    assert caught.value.value == -5e-4
    if exchange:
        assert caught.value.entries == model.N


@pytest.mark.parametrize('end', ('top', 'bottom'))
@pytest.mark.parametrize('water_flow', (False, True))
def test_t15_a_negative_fixed_value_shallower_than_an_accepted_deficit_stops(end, water_flow):
    model = Column(2, 0.1, 1, 0.1, ode_method='batched_stiff', negative_policy='raise',
                   time_weight=0.5 if water_flow else 1.0)
    bc = (-2e-4, 'dirichlet', 0, 'flux') if end == 'top' else (0, 'flux', -2e-4, 'dirichlet')
    model.add_species(1, 'A', 0.02, 1.0, *bc)
    if water_flow:
        _still_water(model)
    far = model.N - 2 if end == 'top' else 1
    extra = np.zeros(model.N)
    extra[far] = 5e-4 / 0.1  # leaves ~-4.5e-4 at the far interior node, deeper than the fixed -2e-4
    model.constants.update(k=400.0, extra=extra)
    model.rates['R'] = 'k*A + extra'
    model.dcdt['A'] = '-R'
    model.integrate_one_timestep(1)
    assert model.A.concentration[far, 1] < -3e-4
    model.set_constants(k=0.0, extra=0.0)
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    expected_node = 0 if end == 'top' else model.N - 1
    assert (caught.value.stage, caught.value.node, caught.value.time_index) == ('transport', expected_node, 2)
    assert caught.value.value == -2e-4
    assert caught.value.entries >= 1


@pytest.mark.parametrize('end', ('top', 'bottom'))
@pytest.mark.parametrize('water_flow', (False, True))
def test_t15_a_removed_fixed_end_deficit_does_not_lower_the_depth_floor(end, water_flow):
    model = Column(0.5, 0.1, 0.5, 0.1, ode_method='batched_stiff', negative_policy='raise',
                   time_weight=0.5 if water_flow else 1.0)
    outflow = -1e-7 if water_flow else -2e-7
    bc = (0.0, 'dirichlet', outflow, 'flux') if end == 'top' else (outflow, 'flux', 0.0, 'dirichlet')
    model.add_species(1, 'A', 1e-6, 1.0, *bc)
    model.add_species(1, 'Gas', init_conc=0.0, mobile=False)
    model.add_partition_equilibrium('A', 'Gas', 1e6)
    if water_flow:
        _still_water(model)
    fixed_node, far_node = (0, model.N - 1) if end == 'top' else (model.N - 1, 0)
    extra = np.zeros(model.N)
    extra[fixed_node] = 4e-4 / 0.1  # leaves -4e-4 at the fixed end (replaced by 0 in step 2)
    extra[far_node] = 1e-4 / 0.1  # leaves ~-8e-5 at the far end (the true lowest accepted deficit)
    model.constants.update(k=400.0, extra=extra)
    model.rates['R'] = 'k*A + extra'
    model.dcdt['A'] = '-R'
    model.integrate_one_timestep(1)
    assert model.A.concentration[fixed_node, 1] < -3.5e-4
    assert -1.5e-4 < model.A.concentration[far_node, 1] < -5e-5
    model.set_constants(k=0.0, extra=0.0)
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    assert (caught.value.stage, caught.value.node, caught.value.time_index, caught.value.entries) == (
        'transport', far_node, 2, 1,
    )


@pytest.mark.parametrize('end,levels,streaming', (
    ('top', (0.0, -4e-4), False), ('top', (-4e-4, 0.0), False), ('top', (0.0, -4e-4), True),
    ('bottom', (0.0, -4e-4), False), ('bottom', (-4e-4, 0.0), False), ('bottom', (0.0, -4e-4), True),
))
def test_t15_a_changing_negative_fixed_value_stops_in_transport(end, levels, streaming):
    options = dict(henry=False, splitting='strang', time_weight=0.5, streaming=streaming)
    model = _column_with_fixed_end(end, levels, 0.0, 0.0, **options)
    with pytest.raises(NegativeConcentrationError) as caught:
        _reaction_starts_in_step_2(model)
    if levels[1] < 0:
        expected_node = 0 if end == 'top' else model.N - 1
    else:
        expected_node = 1 if end == 'top' else model.N - 2
    assert (caught.value.stage, caught.value.node, caught.value.time_index) == ('transport', expected_node, 2)
    assert caught.value.entries == (model.N if levels[1] < 0 else model.N - 1)


@pytest.mark.parametrize('end', ('top', 'bottom'))
@pytest.mark.parametrize('water_flow', (False, True))
def test_t15_a_negative_fixed_value_within_the_limit_passes(end, water_flow):
    model = Column(0.5, 0.1, 0.5, 0.1, ode_method='batched_stiff', negative_policy='raise',
                   time_weight=0.5 if water_flow else 1.0)
    bc = (-5e-7, 'dirichlet', 0, 'flux') if end == 'top' else (0, 'flux', -5e-7, 'dirichlet')
    model.add_species(1, 'A', 0.05, 0.0, *bc)
    if water_flow:
        _still_water(model)
    model.solve(verbose=False)
    node = 0 if end == 'top' else model.N - 1
    assert model.A.concentration[node, -1] == -5e-7


@pytest.mark.parametrize('top', ((1e-4, 1e-4), (0.0, 1e-4)))
def test_t15_a_positive_fixed_end_can_balance_an_outflow(top):
    model = _column_with_fixed_end('top', top, -4.5e-4, 2e-5, cell=2, henry=False, splitting='strang')
    with pytest.raises(NegativeConcentrationError) as caught:
        _reaction_starts_in_step_2(model)
    # Transport accepts its result. The second half reaction then lowers the same cell again.
    assert (caught.value.stage, caught.value.node, caught.value.entries) == ('reaction', 2, 1)


def test_t15_a_negative_exchange_reference_makes_a_new_deficit():
    model = _emptied_column({1: -5e-4})
    model.add_nonlocal_exchange('A', 1.0, c0=-2e-4)
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    assert (caught.value.stage, caught.value.entries) == ('transport', model.N)


def test_t15_the_check_does_not_change_a_column_without_reactions():
    # Here the right-hand side of the next step is ready before the check runs and passes.
    runs = []
    for policy in ('raise', 'allow'):
        model = Column(0.5, 0.1, 1.0, 0.1, ode_method='batched_stiff', negative_policy=policy,
                       time_weight=1.0, advection='upwind', w=-2.0)
        init = np.array([2e-4, 1.0, 0.0, 0.0, -5e-4, -5e-4])
        model.add_species(1, 'A', 0.01, init, 2e-4, 'dirichlet', 0, 'flux')
        model.solve(verbose=False)
        runs.append(model.A.concentration)
    assert runs[0][:, 5].min() < -4e-4  # well below the step-5 limit (~5e-6), so the transport check runs
    assert runs[0][0, -1] == 2e-4  # positive boundary stays intact in the cached RHS
    assert_array_equal(*runs)


@pytest.mark.parametrize('end,path', (
    ('top', 'direct'), ('bottom', 'direct'),
    ('top', 'direct_wf'), ('bottom', 'direct_wf'),
    ('top', 'before_init'), ('top', 'before_init_wf'),
    ('top', 'policy_switch'), ('top', 'flux_to_dirichlet'),
))
def test_t15_an_unchecked_fixed_value_stops_in_transport(end, path):
    water_flow = path in ('direct_wf', 'before_init_wf', 'flux_to_dirichlet')
    policy = 'clip' if path == 'policy_switch' else 'raise'
    kind = 'flux' if path == 'flux_to_dirichlet' else 'dirichlet'
    val = 0.0 if path in ('direct', 'direct_wf') else -0.1
    bc = (val, kind, 0, 'flux') if end == 'top' else (0, 'flux', val, kind)
    model = Column(0.5, 0.1, 0.5, 0.1, ode_method='batched_stiff', negative_policy=policy,
                   time_weight=0.5 if water_flow else 1.0)
    model.add_species(1, 'A', 0.05, 1.0, *bc)
    if water_flow:
        _still_water(model)
    if path in ('before_init', 'before_init_wf'):
        step, call = 1, lambda: model.transport_integrate(1)
    else:
        model.integrate_one_timestep(1)
        if path in ('direct', 'direct_wf'):
            model.species['A']['bc_top_value' if end == 'top' else 'bc_bot_value'] = -0.1
        elif path == 'flux_to_dirichlet':
            model.A.bc_top_type = 'dirichlet'
        else:
            model.negative_policy = 'raise'
        step, call = 2, lambda: model.integrate_one_timestep(2)
    with pytest.raises(NegativeConcentrationError) as caught:
        call()
    expected_node = 0 if end == 'top' else model.N - 1
    assert (caught.value.stage, caught.value.node, caught.value.time_index) == ('transport', expected_node, step)
    assert caught.value.entries >= 1


@pytest.mark.parametrize('water_flow', (False, True))
def test_t15_transport_integrate_step_zero_spreads_accepted_deficit(water_flow):
    model = _emptied_column({5: -5e-4}, water_flow=water_flow)
    model.transport_integrate(0)
    if water_flow:
        assert_allclose(model.A.concentration[5, 0], -5e-4, rtol=1e-6)
    else:
        assert (model.A.concentration[[4, 6], 0] < -5e-5).all()


def test_t15_an_immobile_accepted_deficit_passes_transport():
    model = Column(0.5, 0.1, 0.3, 0.1, ode_method='batched_stiff', negative_policy='raise')
    model.add_species(1, 'A', init_conc=1.0, mobile=False)
    model.constants['k'] = 10.005
    model.rates['R'] = 'k'
    model.dcdt['A'] = '-R'
    model.integrate_one_timestep(1)
    assert_allclose(model.A.concentration[:, 1], -5e-4, rtol=1e-6)
    model.set_constants(k=0.0)
    model.integrate_one_timestep(2)
    assert_allclose(model.A.concentration[:, 2], -5e-4, rtol=1e-6)


@pytest.mark.parametrize('policy', ('clip', 'raise', 'allow'))
@pytest.mark.parametrize('side', ('bc_top_type', 'bc_bot_type'))
def test_t15_invalid_water_flow_boundary_type_keeps_its_error_type(policy, side):
    model = Column(0.5, 0.1, 0.3, 0.1, negative_policy=policy)
    model.add_species(1.0, 'A', 0.001, 1.0, 0, 'flux', 0, 'flux')
    _moving_water(model, 0.0)
    model.integrate_one_timestep(1)
    model.species['A'][side] = 'robin'
    with pytest.raises(InvalidBoundaryConditionError):
        model.integrate_one_timestep(2)
    if policy == 'clip' and side == 'bc_top_type':
        cal = Calibrator(model)
        cal.verbose = False
        with pytest.raises(InvalidBoundaryConditionError):
            cal.min_function([])


@pytest.mark.parametrize('end', ('top', 'bottom'))
def test_t15_a_nonfinite_interior_reference_does_not_hide_a_fixed_end_violation(end):
    bc = (-2e-4, 'dirichlet', 0.0, 'flux') if end == 'top' else (0.0, 'flux', -2e-4, 'dirichlet')
    model = Column(0.4, 0.1, 0.3, 0.1, negative_policy='raise', time_weight=1.0)
    model.add_species(1.0, 'A', 0.3, 1.0, *bc)
    model.integrate_one_timestep(1)
    model.change_concentration_profile('A', 1, np.array([0.0, -5e-4, -np.inf, 0.0, 0.0]))
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    expected_node = 0 if end == 'top' else model.N - 1
    assert (caught.value.stage, caught.value.time_index, caught.value.node, caught.value.entries) == (
        'transport', 2, expected_node, 1,
    )
    assert caught.value.value == -2e-4


@pytest.mark.parametrize('bc_type', ('dirichlet', 'constant'))
@pytest.mark.parametrize('end,D', (('top', 0.1), ('bottom', 0.3)))
def test_t15_a_fixed_end_just_past_the_limit_stops_without_lu_residual(end, D, bc_type):
    value = -1.50000000000002e-6
    bc = (value, bc_type, 0.0, 'flux') if end == 'top' else (0.0, 'flux', value, bc_type)
    model = Column(0.4, 0.1, 0.3, 0.1, time_weight=1.0, negative_policy='raise')
    model.add_species(1.0, 'A', D, 1.0, *bc)
    model.integrate_one_timestep(1)
    model.change_concentration_profile('A', 1, np.full(model.N, -5e-4))
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    expected_node = 0 if end == 'top' else model.N - 1
    assert (caught.value.stage, caught.value.time_index, caught.value.node, caught.value.entries) == (
        'transport', 2, expected_node, 1,
    )
    assert caught.value.value == value


def test_t15_a_negative_bottom_fixed_value_with_top_exchange_stops():
    model = Column(0.5, 0.1, 0.3, 0.1, time_weight=1.0, negative_policy='raise')
    model.add_species(1.0, 'A', 0.02, 1.0, 0.0, 'dirichlet', -2e-4, 'dirichlet')
    model.add_nonlocal_exchange('A', 1.0, c0='top')
    model.integrate_one_timestep(1)
    model.change_concentration_profile('A', 1, np.array([0.0, -5e-4, 0.0, 0.0, 0.0, 0.0]))
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    assert (caught.value.stage, caught.value.time_index, caught.value.node, caught.value.entries) == (
        'transport', 2, 5, 3,
    )
    assert caught.value.value == -2e-4
    assert caught.value.tolerance == pytest.approx(1.5e-6)


def test_t15_moving_water_flow_uses_current_window_and_flux():
    model = Column(0.5, 0.1, 0.3, 0.1, negative_policy='raise')
    model.add_species(1.0, 'A', 0.001, 1.0, 0, 'flux', 0, 'flux')
    q = np.zeros((model.N + 1, model.time.size - 1))
    q[:, 1] = np.linspace(0.08, 0.06, model.N + 1)
    _moving_water(model, q, advection='upwind')
    model.integrate_one_timestep(1)
    model.change_concentration_profile('A', 1, np.array([0.0, 0.0, -5e-4, 0.0, 0.0, 0.0]))
    model.integrate_one_timestep(2)
    assert_allclose(model.profiles['A'][3], -7.605448392e-5, rtol=1e-6)


def test_t15_check_negative_handles_nonfinite_reference_nan_spread_and_exact_floor(monkeypatch):
    model = Column(0.4, 0.1, 0.3, 0.1, negative_policy='raise')
    model.add_species(1.0, 'A', 0.02, 1.0, 0.0, 'flux', 0.0, 'flux')
    values = np.array([-1e-3, 0.0, 0.0, 0.0, 0.0])

    with pytest.raises(NegativeConcentrationError) as caught:
        model._check_negative('reaction', 1, {'A': values}, {'A': np.array([-np.inf, 0.0, 0.0, 0.0, 0.0])})
    assert (caught.value.stage, caught.value.node, caught.value.entries, caught.value.value) == (
        'reaction', 0, 1, -1e-3,
    )

    nan_spread = np.array([np.nan, 0.0, 0.0, 0.0, 0.0])
    monkeypatch.setattr(model, '_spread_deficit', lambda name, held, i: (0.0, nan_spread))
    with pytest.raises(NegativeConcentrationError) as caught:
        model._check_negative('transport', 1, {'A': values}, {'A': np.zeros(model.N)})
    assert (caught.value.stage, caught.value.node, caught.value.entries, caught.value.value) == (
        'transport', 0, 1, -1e-3,
    )

    exact = np.array([-5e-4 * _HELD_ROUND_OFF, 0.0, 0.0, 0.0, 0.0])
    model._check_negative('reaction', 1, {'A': exact}, {'A': np.array([-5e-4, 0.0, 0.0, 0.0, 0.0])})


@pytest.mark.parametrize('end', ('top', 'bottom'))
def test_t15_still_water_fixed_end_does_not_absorb_neighbor_deficit(end):
    bc = (-2e-6, 'dirichlet', 0.0, 'flux') if end == 'top' else (0.0, 'flux', -2e-6, 'dirichlet')
    model = Column(0.4, 0.1, 0.3, 0.1, time_weight=0.5, negative_policy='raise')
    model.add_species(1.0, 'A', 0.02, 1.0, *bc)
    _still_water(model)
    model.integrate_one_timestep(1)
    profile = np.zeros(model.N)
    fixed_node, neighbor = (0, 1) if end == 'top' else (model.N - 1, model.N - 2)
    profile[neighbor] = -5e-4
    model.change_concentration_profile('A', 1, profile)
    with pytest.raises(NegativeConcentrationError) as caught:
        model.integrate_one_timestep(2)
    assert (caught.value.stage, caught.value.time_index, caught.value.node, caught.value.entries) == (
        'transport', 2, fixed_node, 1,
    )
    assert caught.value.value == -2e-6
    assert caught.value.tolerance == pytest.approx(1.5e-6)


@pytest.mark.parametrize('streaming', (True, False), ids=('set_state', 'change_concentration_profile'))
def test_t15_input_checks_still_reject_a_repeated_negative_profile(streaming):
    model = Column(0.4, 0.1, 0.3, 0.1, negative_policy='allow', streaming=streaming)
    model.add_species(1.0, 'A', 0.02, -5e-4, 0.0, 'flux', 0.0, 'flux')
    if streaming:
        model.step(0.1)
    else:
        model.integrate_one_timestep(1)
    model.negative_policy = 'raise'
    profile = np.full(model.N, -5e-4)
    with pytest.raises(NegativeConcentrationError) as caught:
        if streaming:
            model.set_state({'A': profile})
        else:
            model.change_concentration_profile('A', 1, profile)
    assert (caught.value.stage, caught.value.entries, caught.value.value) == ('input', model.N, -5e-4)
