"""Run-out warning tests for fixed-step explicit solvers (rk4, butcher5)."""

import warnings

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from porousmedialab import (
    Batch,
    Column,
    NegativeConcentrationError,
    ReactionStepWarning,
    TransportStabilityWarning,
    desolver,
)
from tests.test_streaming_step import assert_bits

EXPLICIT = ('rk4', 'butcher5')


def _late_run_out_batch(method, *, streaming=False, negative_policy='clip'):
    model = Batch(1.0, 0.1, method, N=3, streaming=streaming, negative_policy=negative_policy)
    model.add_species('A', [10.0, 0.9, 5.0])
    model.add_species('P', 0.0)
    model.constants.update(k=2.0, Km=1e-4)
    model.rates['R'] = 'k * A / (Km + A)'
    model.dcdt.update(A='-R', P='R')
    return model


def _late_run_out_column(method, *, streaming=False):
    model = Column(0.5, 0.1, 1.0, 0.1, ode_method=method, streaming=streaming)
    init_a = np.array([10.0, 10.0, 10.0, 0.9, 10.0, 10.0])
    model.add_species(1.0, 'A', 0.0, init_a, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    model.add_species(1.0, 'P', 0.0, 0.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    model.constants.update(k=2.0, Km=1e-4)
    model.rates['R'] = 'k * A / (Km + A)'
    model.dcdt.update(A='-R', P='R')
    return model


def _transport_undershoot_column(method, *, tr_reaction):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', TransportStabilityWarning)
        model = Column(10.0, 0.5, 5.0, 0.5, w=2.0, ode_method=method)
        ini = np.zeros(21)
        ini[8:11] = 1.0
        model.add_species(1.0, 'Tr', 0.05, ini, 0.0, 'dirichlet', 0.0, 'flux')
        model.add_species(1.0, 'B', 0.1, 1.0, 1.0, 'dirichlet', 0.0, 'flux')
    model.constants['k'] = 0.01
    model.rates['R'] = 'k * B'
    model.dcdt['B'] = '-R'
    if tr_reaction == 'slow':
        model.rates['S'] = 'k * Tr'
        model.dcdt['Tr'] = '-S'
    elif tr_reaction == 'consume':
        model.constants.update(k_tr=0.2, Km=0.1)
        model.rates['S'] = 'k_tr * Tr / (Km + Tr)'
        model.dcdt['Tr'] = '-S'
    return model


def _capture_first_overshoot(model, species, node, monkeypatch):
    """Spy on desolver.ode_integrate to record the first unclipped negative value."""
    integrate = desolver.ode_integrate
    recorded = []

    def spy(*args, **kwargs):
        result = integrate(*args, **kwargs)
        val = float(result[0][species][node])
        if not recorded and val < 0:
            recorded.append(val)
        return result

    monkeypatch.setattr(desolver, 'ode_integrate', spy)
    return recorded


@pytest.mark.parametrize('method', EXPLICIT)
def test_late_run_out_batch_solve_and_step(method, monkeypatch):
    model = _late_run_out_batch(method)
    assert model.check().ok
    overshoot = _capture_first_overshoot(model, 'A', 1, monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)
    assert len(caught) == 1
    entry = caught[0]
    assert entry.category is ReactionStepWarning
    assert entry.filename == __file__
    msg = str(entry.message)
    assert f"'A' ran out in a reaction step of {method!r} at cell 1 (t = 0.5)." in msg
    assert f'The reactions took {-overshoot[0]:.6g} too much' in msg
    assert "ode_method='batched_stiff'" in msg
    assert "mass_balance()['A'].clamp" in msg
    assert 'once per model' in msg

    stream = _late_run_out_batch(method, streaming=True)
    stream_overshoot = _capture_first_overshoot(stream, 'A', 1, monkeypatch)
    per_step = []
    for _ in range(10):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            stream.step(0.1)
        per_step.append(caught)
    assert [len(w) for w in per_step] == [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    entry = per_step[4][0]
    assert entry.category is ReactionStepWarning
    assert entry.filename == __file__
    msg = str(entry.message)
    assert f"'A' ran out in a reaction step of {method!r} at cell 1 (t = 0.5)." in msg
    assert f'The reactions took {-stream_overshoot[0]:.6g} too much' in msg
    assert "mass_balance()['A'].clamp" in msg


@pytest.mark.parametrize('method', EXPLICIT)
def test_late_run_out_column_solve_and_step(method, monkeypatch):
    model = _late_run_out_column(method)
    assert model.check().ok
    overshoot = _capture_first_overshoot(model, 'A', 3, monkeypatch)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)
    assert len(caught) == 1
    entry = caught[0]
    assert entry.category is ReactionStepWarning
    assert entry.filename == __file__
    msg = str(entry.message)
    assert f"'A' ran out in a reaction step of {method!r} at node 3 (x = 0.3, t = 0.5)." in msg
    assert f'The reactions took {-overshoot[0]:.6g} too much' in msg
    assert "mass_balance()['A'].clamp" in msg

    stream = _late_run_out_column(method, streaming=True)
    stream_overshoot = _capture_first_overshoot(stream, 'A', 3, monkeypatch)
    per_step = []
    for _ in range(10):
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            stream.step(0.1)
        per_step.append(caught)
    assert [len(w) for w in per_step] == [0, 0, 0, 0, 1, 0, 0, 0, 0, 0]
    entry = per_step[4][0]
    assert entry.category is ReactionStepWarning
    assert entry.filename == __file__
    msg = str(entry.message)
    assert f"'A' ran out in a reaction step of {method!r} at node 3 (x = 0.3, t = 0.5)." in msg
    assert f'The reactions took {-stream_overshoot[0]:.6g} too much' in msg


@pytest.mark.parametrize('method', EXPLICIT)
def test_two_species_names_largest_relative_to_tolerance(method):
    # A has larger raw overshoot (-0.02 vs -0.005) and is registered first,
    # but B has a far larger overshoot relative to its own tolerance (500 vs 2).
    model = Batch(0.1, 0.1, method, rtol=1e-12)
    model.add_species('A', 0.08, atol=1e-2)
    model.add_species('B', 0.005, atol=1e-5)
    model.constants.update(kA=1.0, kB=0.1)
    model.rates.update(RA='kA', RB='kB')
    model.dcdt.update(A='-RA', B='-RB')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)
    assert len(caught) == 1
    msg = str(caught[0].message)
    assert "'B' ran out" in msg
    assert 'The reactions took 0.005 too much' in msg
    assert "mass_balance()['B'].clamp" in msg

    # Explicit negative_tol=0.0: shared zero tolerance falls back to largest clip magnitude.
    zero_tol = Batch(0.1, 0.1, method, negative_tol=0.0)
    zero_tol.add_species('A', 0.08, atol=1e-2)
    zero_tol.add_species('B', 0.005, atol=1e-5)
    zero_tol.constants.update(kA=1.0, kB=0.1)
    zero_tol.rates.update(RA='kA', RB='kB')
    zero_tol.dcdt.update(A='-RA', B='-RB')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        zero_tol.solve(verbose=False)
    assert len(caught) == 1
    assert "'A' ran out" in str(caught[0].message)


@pytest.mark.parametrize('method', EXPLICIT)
def test_no_warning_for_safe_within_tol_and_other_policies(method):
    # Smooth decay without run-out.
    decay = Batch(1.0, 0.1, method)
    decay.add_species('A', 1.0)
    decay.constants['k'] = 0.5
    decay.rates['R'] = 'k * A'
    decay.dcdt['A'] = '-R'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        decay.solve(verbose=False)
    assert not caught

    # Clip within tolerance: clamp_count.total > 0, beyond_tolerance == 0 -> silent.
    within = Batch(0.1, 0.1, method, atol=1e-2)
    within.add_species('A', 0.095)
    within.constants['k'] = 1.0
    within.rates['R'] = 'k'
    within.dcdt['A'] = '-R'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        within.solve(verbose=False)
    assert within.clamp_count.total == 1
    assert within.clamp_count.beyond_tolerance == 0
    assert not caught

    # negative_policy='allow': stays negative, no warning.
    allowed = _late_run_out_batch(method, negative_policy='allow')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        allowed.solve(verbose=False)
    assert not caught

    # negative_policy='raise': raises NegativeConcentrationError, no ReactionStepWarning.
    raised = _late_run_out_batch(method, negative_policy='raise')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        with pytest.raises(NegativeConcentrationError):
            raised.solve(verbose=False)
    assert not [w for w in caught if issubclass(w.category, ReactionStepWarning)]


@pytest.mark.parametrize('method', ('batched_stiff', 'scipy'))
def test_no_warning_for_adaptive_solvers(method):
    # Late run-out model of test 1.
    model = _late_run_out_batch(method)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)
    assert not [w for w in caught if issubclass(w.category, ReactionStepWarning)]

    # Constant sink that clips beyond tolerance even in adaptive solvers.
    clipped = Batch(0.1, 0.1, method)
    clipped.add_species('A', 0.05)
    clipped.constants['k'] = 1.0
    clipped.rates['R'] = 'k'
    clipped.dcdt['A'] = '-R'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        clipped.solve(verbose=False)
    assert clipped.clamp_count.beyond_tolerance > 0
    assert not [w for w in caught if issubclass(w.category, ReactionStepWarning)]


@pytest.mark.parametrize('method', EXPLICIT)
def test_warns_once_per_model_across_steps_and_second_solve(method):
    model = Batch(1.0, 0.1, method, N=3)
    model.add_species('A', [10.0, 0.9, 1.3])
    model.add_species('P', 0.0)
    model.constants.update(k=2.0, Km=1e-4)
    model.rates['R'] = 'k * A / (Km + A)'
    model.dcdt.update(A='-R', P='R')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)
        assert model.clamp_count.beyond_tolerance == 2
        model.solve(verbose=False)
    assert [w.category for w in caught] == [ReactionStepWarning]

    fresh = _late_run_out_batch(method)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        fresh.solve(verbose=False)
    assert [w.category for w in caught] == [ReactionStepWarning]


@pytest.mark.parametrize('method', EXPLICIT)
def test_warning_as_error_rolls_back_streaming_and_commits_history(method):
    # Streaming: rollback leaves state, clamp_count, and mass_balance as before the step,
    # and the step can be repeated.
    stream = _late_run_out_batch(method, streaming=True)
    for _ in range(4):
        stream.step(0.1)
    before_state = stream.get_state()
    before_clamps = stream.clamp_count
    before_balance = stream.mass_balance()

    with warnings.catch_warnings():
        warnings.simplefilter('error', ReactionStepWarning)
        with pytest.raises(ReactionStepWarning, match="'A' ran out"):
            stream.step(0.1)

    assert_bits(stream.get_state(), before_state)
    assert stream.clamp_count == before_clamps
    after_balance = stream.mass_balance()
    assert after_balance.steps == before_balance.steps
    for name in ('A', 'P'):
        assert_array_equal(after_balance[name].end, before_balance[name].end)
        assert_array_equal(after_balance[name].clamp, before_balance[name].clamp)

    # Repeating the step succeeds and still emits the warning once.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        report = stream.step(0.1)
    assert report.step_index == 5
    assert [w.category for w in caught] == [ReactionStepWarning]

    # History mode: the step is completely written before the warning raises.
    hist = _late_run_out_batch(method)
    with warnings.catch_warnings():
        warnings.simplefilter('error', ReactionStepWarning)
        with pytest.raises(ReactionStepWarning, match="'A' ran out"):
            hist.solve(verbose=False)
    assert hist.species['A']['concentration'][1, 5] == 0.0
    assert hist.profiles['A'][1] == 0.0
    assert hist.species['P']['concentration'][1, 5] > hist.species['P']['concentration'][1, 4]
    assert hist.species['A']['rates'][1, 5] < 0.0
    assert hist.estimated_rates['R'][1, 4] > 0.0
    assert hist.clamp_count.beyond_tolerance > 0


@pytest.mark.parametrize('method', EXPLICIT)
def test_transport_undershoot_without_depletion_stays_silent(method):
    for tr_reaction in ('none', 'slow'):
        model = _transport_undershoot_column(method, tr_reaction=tr_reaction)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter('always')
            model.solve(verbose=False)
        assert model.clamp_count.beyond_tolerance > 0
        assert model.clamp_count.by_species['Tr'] > 0
        assert not [w for w in caught if issubclass(w.category, ReactionStepWarning)]


@pytest.mark.parametrize('method', EXPLICIT)
def test_transport_undershoot_consumed_warns_with_reaction_fall_only(method, monkeypatch):
    model = _transport_undershoot_column(method, tr_reaction='consume')
    integrate = desolver.ode_integrate
    step1 = []

    def spy(profiles, *args, **kwargs):
        pre = profiles['Tr'].copy()
        result = integrate(profiles, *args, **kwargs)
        if not step1:
            step1.append((pre, result[0]['Tr'].copy()))
        return result

    monkeypatch.setattr(desolver, 'ode_integrate', spy)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)
    assert len(caught) == 1
    entry = caught[0]
    assert entry.category is ReactionStepWarning
    assert entry.filename == __file__
    pre, raw = step1[0]
    fall = np.minimum(pre, 0.0) - raw
    node = int(np.argmax(fall))
    assert pre[node] < -0.1
    msg = str(entry.message)
    assert (
        f"'Tr' ran out in a reaction step of {method!r} at node {node} "
        f"(x = {model.x[node]:.6g}, t = 0.5)."
    ) in msg
    assert f'The reactions took {fall[node]:.6g} too much' in msg
    assert f'{-raw[node]:.6g}' not in msg


@pytest.mark.parametrize('method', EXPLICIT)
def test_run_out_names_largest_fall_with_tiny_explicit_tolerance(method):
    model = Batch(0.125, 0.125, method, negative_tol=1e-320)
    model.add_species('A', 0.125)
    model.add_species('B', 0.125)
    model.dcdt.update(A='-2', B='-9')

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)

    assert [entry.category for entry in caught] == [ReactionStepWarning]
    assert "'B' ran out" in str(caught[0].message)


@pytest.mark.parametrize('method', EXPLICIT)
def test_negative_start_with_sub_tolerance_reaction_fall_stays_silent(method):
    model = Batch(0.125, 0.125, method, negative_tol=1 / 128)
    model.add_species('A', -1.0)
    model.dcdt['A'] = '-1/32'  # 1/256 further fall, about 1 unit clipped in total.

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)

    assert model.clamp_count.beyond_tolerance == 1
    assert model.clamp_count.max_correction == pytest.approx(1 + 1 / 256)
    assert not caught
