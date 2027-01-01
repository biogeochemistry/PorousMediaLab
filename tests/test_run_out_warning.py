"""Run-out warnings for fixed-step and adaptive reaction solvers."""

import warnings

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from porousmedialab import (
    Batch,
    Column,
    Fixed,
    NegativeConcentrationError,
    NoFlux,
    ReactionStepWarning,
    TransportStabilityWarning,
    desolver,
    reaction_backend,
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


def _run_out_messages(caught):
    return [str(w.message) for w in caught
            if w.category is ReactionStepWarning and 'ran out' in str(w.message)]


@pytest.mark.parametrize('method', EXPLICIT)
def test_fixed_step_warning_check_tolerates_underflow(method):
    model = Batch(1., 1., method, streaming=True)
    model.add_species('O', .25)
    model.add_species('Q', 0., atol=1e10)
    model.dcdt.update(O='-1.', Q='-1e-300')
    with warnings.catch_warnings(record=True) as caught, np.errstate(under='raise'):
        warnings.simplefilter('always')
        report = model.step(1.)
    assert report.step_index == model.step_index == 1
    expected = (
        f"'O' ran out in a reaction step of {method!r} at cell 0 (t = 1). "
        "The reactions took 0.75 too much, and clipping to zero added this amount, "
        "so the products can be too large. A smaller dt may not help. "
        "Use ode_method='batched_stiff'. mass_balance()['O'].clamp gives the "
        "amount added during the run. This warning appears once per model."
    )
    assert _run_out_messages(caught) == [expected]


def _require_backend(backend):
    if backend == 'compiled' and not reaction_backend.available():
        pytest.skip('compiled backend unavailable')


@pytest.mark.parametrize('method, backend', [
    ('scipy', 'numpy'), ('scipy_sequential', 'numpy'),
    ('batched_stiff', 'numpy'), ('batched_stiff', 'compiled'),
])
@pytest.mark.parametrize('rate', ['k', 'where(O > 0, k, 0)', 'k*O/(K + O)'])
def test_adaptive_run_out_and_smooth_depletion(method, backend, rate):
    _require_backend(backend)
    model = Batch(5.1, 0.1, method, reaction_backend=backend)
    model.add_species('O', 1.0)
    model.add_species('P', 0.0)
    model.constants.update(k=1.0, K=0.01)
    model.rates['R'] = rate
    model.dcdt.update(O='-R', P='R')
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)
    messages = _run_out_messages(caught)
    if rate == 'k*O/(K + O)':
        assert not messages
        assert model.profiles['P'][0] == pytest.approx(1.0, abs=1e-4)
        return
    assert len(messages) == 1
    assert f"'O' ran out in a reaction step of {method!r} at cell 0" in messages[0]
    assert "falls smoothly to zero with 'O', for example k*O/(K + O)." in messages[0]
    assert "If they all do, use a smaller rtol and atol." in messages[0]
    assert "mass_balance()['O'].clamp gives the clipping correction of the run." in messages[0]
    assert model.profiles['P'][0] > 4.9


@pytest.mark.parametrize('method', ['scipy', 'scipy_sequential'])
def test_adaptive_run_out_check_tolerates_subnormal_start(method):
    model = Batch(1., 1., method, streaming=True)
    model.add_species('O', 1e-310)
    model.dcdt['O'] = '-1e-10'
    with warnings.catch_warnings(record=True) as caught, np.errstate(under='raise'):
        warnings.simplefilter('always')
        report = model.step(1.)
        assert np.geterr()['under'] == 'raise'
    assert report.step_index == 1
    assert model.profiles['O'][0] == 1e-75
    assert report.clamp_amounts['O'] == pytest.approx(1e-10, rel=1e-12, abs=0.)
    assert not _run_out_messages(caught)


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
def test_adaptive_warning_uses_local_node_scale(splitting):
    model = Column(0.2, 0.1, 1.0, 1.0, streaming=True, splitting=splitting)
    model.add_species('O', theta=1., init_conc=[100., 1., 0.75], mobile=False)
    model.dcdt['O'] = '-0.8'
    with pytest.warns(ReactionStepWarning, match=r"'O'.*node 2 \(x = 0.2, t = 1\)"):
        model.step(1.0)


@pytest.mark.parametrize('negative_tol', [0., 0.02])
@pytest.mark.parametrize('units, warns', [(20, False), (50, True)])
def test_adaptive_warning_uses_30_species_tolerances(negative_tol, units, warns):
    model = Batch(1.0, 1.0, atol=1e-2, rtol=1e-4, negative_tol=negative_tol)
    model.add_species('O', 0.01, atol=1e-4)
    model.constants['k'] = 0.01 + units * (1e-4 + 1e-4 * 0.01)
    model.dcdt['O'] = '-k'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.solve(verbose=False)
    assert model.clamp_count.beyond_tolerance == (negative_tol == 0)
    assert bool(_run_out_messages(caught)) == warns


@pytest.mark.parametrize('policy', ['clip', 'raise', 'allow'])
def test_adaptive_warning_ignores_transport_deficit_and_other_policies(policy):
    if policy == 'clip':
        model = _transport_undershoot_column('scipy', tr_reaction='none')
    else:
        model = Batch(1., 1., negative_policy=policy)
        model.add_species('O', 0.1)
        model.dcdt['O'] = '-1.0'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if policy == 'raise':
            with pytest.raises(NegativeConcentrationError):
                model.solve(verbose=False)
        else:
            model.solve(verbose=False)
    if policy == 'clip':
        assert model.clamp_count.beyond_tolerance > 0
    assert not _run_out_messages(caught)


def test_adaptive_warning_after_large_prior_stock():
    model = Batch(2., 1., streaming=True)
    model.add_species('O', 1e4)
    model.add_species('P', 0.)
    model.constants.update(k=1e4, w=0.)
    model.rates['R'] = 'k'
    model.dcdt.update(O='-R', P='w * R')
    model.step(1.)
    model.set_constants(k=.001, w=1.)
    with pytest.warns(ReactionStepWarning, match=r"'O'.*cell 0 \(t = 2\)"):
        model.step(1.)
    assert model.profiles['P'][0] == pytest.approx(.001)


def test_adaptive_warning_as_error_commits_history():
    model = Batch(1., 1., 'batched_stiff')
    model.add_species('O', .75)
    model.add_species('P', 0.)
    model.dcdt.update(O='-1.0', P='1.0')
    with pytest.raises(ReactionStepWarning, match="'O' ran out"), warnings.catch_warnings():
        warnings.simplefilter('error', ReactionStepWarning)
        model.solve(verbose=False)
    assert model.species['O']['concentration'][0, 1] == model.profiles['O'][0] == 1e-75
    assert model.species['P']['concentration'][0, 1] == model.profiles['P'][0] == pytest.approx(1.)
    assert model.reaction_solver_stats.calls == 1
    assert model.clamp_count.total == 1


def test_adaptive_strang_second_half_warning_rollback(monkeypatch):
    model = Column(0.2, 0.1, 1., 1., streaming=True, splitting='strang')
    model.add_species('O', theta=1., init_conc=.75, mobile=False)
    model.dcdt['O'] = '-1.0'
    before = model.get_state()
    with pytest.raises(ReactionStepWarning, match=r"'O' ran out.*took about 0.25"), warnings.catch_warnings():
        warnings.simplefilter('error', ReactionStepWarning)
        model.step(1.)
    assert_bits(model.get_state(), before)
    assert model.mass_balance().steps == 0

    def fail_commit():
        raise ValueError('commit failed')

    with monkeypatch.context() as patch:
        patch.setattr(model, '_commit_stream_transport', fail_commit)
        with pytest.warns(ReactionStepWarning), pytest.raises(ValueError, match='commit failed'):
            model.step(1.)
    assert_bits(model.get_state(), before)
    with pytest.warns(ReactionStepWarning, match="'O' ran out"):
        assert model.step(1.).step_index == 1


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
@pytest.mark.parametrize('mobile', [False, True])
def test_monolithic_warns_for_a_constant_sink(backend, mobile):
    _require_backend(backend)
    model = Column(0.2, 0.1, 1., 1., streaming=True, coupling='monolithic',
                   ode_method='batched_stiff', reaction_backend=backend)
    transport = dict(D=.01, top=NoFlux(), bottom=NoFlux()) if mobile else dict(mobile=False)
    model.add_species('O', theta=1., init_conc=.75, **transport)
    model.add_species('P', theta=1., init_conc=0., mobile=False)
    model.dcdt.update(O='-1.0', P='1.0')
    with pytest.warns(ReactionStepWarning, match="'O' ran out in a reaction step of 'monolithic'"):
        report = model.step(1.)
    assert report.clamp_amounts['O'] > 0
    np.testing.assert_allclose(model.profiles['P'], 1.)


def test_monolithic_transport_undershoot_without_net_sink_stays_silent():
    model = Column(0.2, 0.1, 1., 1., streaming=True, coupling='monolithic', ode_method='batched_stiff')
    model.add_species('O', theta=1., init_conc=.01, D=.1, top=Fixed(-1.), bottom=NoFlux())
    model.dcdt['O'] = '0.001'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        report = model.step(1.)
    assert report.clamp_amounts['O'] > .01
    assert not _run_out_messages(caught)


@pytest.mark.parametrize('sink', [1e-8, 1.], ids=['tiny sink', 'active sink'])
def test_monolithic_warning_counts_only_what_the_sink_can_take(sink):
    dt = .5
    model = Column(10., .5, dt, dt, w=2., streaming=True, coupling='monolithic',
                   ode_method='batched_stiff', reaction_backend='numpy')
    start = np.zeros(model.N)
    start[8:11] = 1.
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.add_species('O', theta=1., D=.05, init_conc=start, top=Fixed(0.), bottom=NoFlux())
        model.constants['k'] = sink
        model.dcdt['O'] = '-k'
        report = model.step(dt)
    assert report.clamp_amounts['O'] > .1
    messages = _run_out_messages(caught)
    if sink == 1e-8:
        assert not messages
    else:
        assert len(messages) == 1
        amount = messages[0].split(' too much', 1)[0].rsplit(' ', 1)[-1]
        assert float(amount) == sink * dt
        assert f'The reactions took about {amount} too much' in messages[0]


def test_monolithic_warning_reports_a_lower_bound_on_clipping(monkeypatch):
    dt = .5
    node = 7
    model = Column(10., .5, dt, dt, w=2., streaming=True, coupling='monolithic',
                   ode_method='batched_stiff', reaction_backend='numpy')
    start = np.zeros(model.N)
    start[8:11] = 1.
    sink = np.zeros(model.N)
    sink[node] = 6.1e-5
    tally = model._tally_monolithic_clamps
    corrections = []

    def record_correction(tr, names, raw, clip, committed, chemistry):
        corrections.append(committed[tr.names.index('O')][node] - raw[names.index('O')][node])
        return tally(tr, names, raw, clip, committed, chemistry)

    monkeypatch.setattr(model, '_tally_monolithic_clamps', record_correction)
    model.add_species('O', theta=1., D=.05, init_conc=start, top=Fixed(0.), bottom=NoFlux())
    model.constants['k'] = sink
    model.dcdt['O'] = '-k'
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        model.step(dt)

    messages = _run_out_messages(caught)
    assert len(messages) == 1
    assert f"'O' ran out in a reaction step of 'monolithic' at node {node} " in messages[0]
    printed_amount = float(f'{sink[node] * dt:.6g}')
    assert f'The reactions took about {printed_amount:.6g} too much, ' in messages[0]
    assert 'the clip added at least this amount' in messages[0]
    correction, = corrections
    assert correction > printed_amount
