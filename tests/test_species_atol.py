"""Tests for per-species absolute tolerance (add_species(..., atol=...))."""

import pickle
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from porousmedialab import (
    Batch,
    Column,
    Fixed,
    NegativeConcentrationError,
    NoFlux,
    desolver,
    reaction_backend,
    rosenbrock,
)


BACKENDS = ('numpy', 'compiled')
_COUNTER_FIELDS = (
    'node_attempts',
    'node_accepted',
    'node_rejected',
    'node_positivity_rejected',
    'max_node_attempts',
)


def _require_backend(backend):
    if backend == 'compiled' and not reaction_backend.available():
        pytest.skip('compiled backend unavailable')


def _counters(stats):
    return tuple(getattr(stats, field) for field in _COUNTER_FIELDS)


def _monod_column(
    backend='numpy',
    threads=1,
    *,
    ode_method='batched_stiff',
    rtol=1e-4,
    atol=1e-9,
    tend=1.0,
    dt=0.01,
    negative_policy='raise',
    negative_tol=1e-6,
    streaming=False,
    species_atol=None,
    fallback=False,
    **kwargs,
):
    overrides = species_atol or {}
    model = Column(
        2, 0.05, tend, dt,
        ode_method=ode_method,
        rtol=rtol,
        atol=atol,
        negative_policy=negative_policy,
        negative_tol=negative_tol,
        reaction_backend=backend,
        reaction_threads=threads,
        streaming=streaming,
        **kwargs,
    )
    model.add_species(0.8, 'O2', 1.0, 0.0, 0.3, 'dirichlet', 0.0, 'flux',
                      atol=overrides.get('O2'))
    model.add_species(0.8, 'NO3', 1.0, 0.0, 0.05, 'dirichlet', 0.0, 'flux',
                      atol=overrides.get('NO3'))
    model.add_species(0.2, 'OM', 0, 5, 5, 'dirichlet', 0, 'flux',
                      int_transport=False, atol=overrides.get('OM'))
    model.constants.update(V=20.0, Km=1e-3, Kn=1e-3, KOM=0.5, Ki=1e-3)
    if fallback:
        model.rates.update(
            R1='np.maximum(V*O2/(Km+O2)*OM/(KOM+OM), 0)',
            R2='V*NO3/(Kn+NO3)*Ki/(Ki+O2)*OM/(KOM+OM)',
        )
    else:
        model.rates.update(
            R1='V*O2/(Km+O2)*OM/(KOM+OM)',
            R2='V*NO3/(Kn+NO3)*Ki/(Ki+O2)*OM/(KOM+OM)',
        )
    model.dcdt.update(O2='-R1', NO3='-0.8*R2', OM='-0.25*(R1+R2)')
    return model


def _implicit_ph_model(kind='batch', backend='numpy', *, species_atol=None,
                       atol=1e-8, negative_tol=1e-7, streaming=False):
    overrides = species_atol or {}
    opts = dict(
        ode_method='batched_stiff',
        ph_coupling='implicit',
        negative_policy='raise',
        negative_tol=negative_tol,
        rtol=1e-2,
        atol=atol,
        reaction_backend=backend,
        streaming=streaming,
    )
    if kind == 'batch':
        model = Batch(0.5, 0.05, N=4, **opts)
        model.add_species('A', np.array([1.0, 1.1, 1.2, 1.3]), atol=overrides.get('A'))
        model.add_species('Bg', np.linspace(0.05, 0.2, 4), atol=overrides.get('Bg'))
        model.add_species('O2', np.array([0.3, 0.05, 1e-3, 1e-4]), atol=overrides.get('O2'))
    else:
        model = Column(1.0, 0.25, 0.5, 0.05, porosity=0.8, **opts)
        model.add_species(name='A', D=0.0, init_conc=np.linspace(1.0, 1.3, model.N),
                          int_transport=False, phase='aqueous', atol=overrides.get('A'))
        model.add_species(name='Bg', D=0.0, init_conc=np.linspace(0.05, 0.2, model.N),
                          int_transport=False, phase='aqueous', atol=overrides.get('Bg'))
        model.add_species(name='O2', D=0.05, init_conc=np.array([0.3, 0.05, 1e-3, 1e-4, 1e-4]),
                          top=Fixed(0.3), bottom=NoFlux(),
                          int_transport=True, phase='aqueous', atol=overrides.get('O2'))
    model.add_acid(('HA', 'An'), 7.0, total='A')
    model.add_background_charge('Bg')
    model.constants.update(V=40.0, Km=1e-3)
    model.rates['R_ox'] = 'V * O2 / (Km + O2) * (1.0 + 0.05 * pH)'
    model.dcdt.update(A='0.01 * R_ox', O2='-R_ox')
    return model


def _assert_histories_equal(a, b):
    assert tuple(a.species) == tuple(b.species)
    for name in a.species:
        assert_array_equal(a.species[name]['concentration'], b.species[name]['concentration'])


def _assert_profiles_equal(a, b):
    assert tuple(a.species) == tuple(b.species)
    for name in a.species:
        assert_array_equal(a.profiles[name], b.profiles[name])


# ---------------------------------------------------------------------------
# T1: input validation and registration (kills M11)
# ---------------------------------------------------------------------------

def _register_form(form, atol):
    if form == 'batch':
        model = Batch(1.0, 0.1)
        model.add_species('O2', 0.3, atol=atol)
        return model
    model = Column(1.0, 0.25, 1.0, 0.1, porosity=0.8)
    if form == 'column_kw':
        model.add_species('O2', D=1.0, init_conc=0.3, top=Fixed(0.3), atol=atol)
    else:
        model.add_species(0.8, 'O2', 1.0, 0.3, 0.3, 'dirichlet', 0.0, 'flux', atol=atol)
    return model


@pytest.mark.parametrize('form', ['batch', 'column_kw', 'column_legacy'])
@pytest.mark.parametrize('bad', [0.0, -1e-8, float('nan'), float('inf'), True, '1e-8'])
def test_t1_invalid_atol_raises_before_registration(form, bad):
    model = Batch(1.0, 0.1) if form == 'batch' else Column(1.0, 0.25, 1.0, 0.1, porosity=0.8)
    with pytest.raises(ValueError, match=r"add_species\('O2'\): atol must be a positive finite number"):
        if form == 'batch':
            model.add_species('O2', 0.3, atol=bad)
        elif form == 'column_kw':
            model.add_species('O2', D=1.0, init_conc=0.3, top=Fixed(0.3), atol=bad)
        else:
            model.add_species(0.8, 'O2', 1.0, 0.3, 0.3, 'dirichlet', 0.0, 'flux', atol=bad)
    assert 'O2' not in model.species
    assert 'O2' not in model.profiles
    assert 'O2' not in model.dcdt


@pytest.mark.parametrize('form', ['batch', 'column_kw', 'column_legacy'])
def test_t1_valid_atol_coercion_and_default_absence(form):
    default_model = _register_form(form, None)
    assert 'atol' not in default_model.species['O2']

    for raw in (np.float32(1e-8), 1):
        model = _register_form(form, raw)
        stored = model.species['O2']['atol']
        assert type(stored) is float
        assert stored == float(raw)


def test_t1_atol_is_keyword_only():
    batch = Batch(1.0, 0.1)
    with pytest.raises(TypeError):
        batch.add_species('O2', 0.3, False, 'clip', 1e-8)


# ---------------------------------------------------------------------------
# T2: bitwise no-op when explicit atol equals model atol on every route
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('route', [
    ('batched_stiff', 'numpy', 1, False),
    ('batched_stiff', 'compiled', 1, False),
    ('batched_stiff', 'compiled', 4, False),
    ('scipy', 'numpy', 1, False),
    ('scipy_sequential', 'numpy', 1, False),
    ('batched_stiff', 'numpy', 1, True),
])
def test_t2_explicit_equal_atol_is_bitwise_noop(route):
    ode_method, backend, threads, fallback = route
    _require_backend(backend)
    opts = dict(ode_method=ode_method, backend=backend, threads=threads,
                rtol=1e-3, atol=1e-8, tend=0.2, dt=0.02,
                negative_policy='clip', negative_tol=None, fallback=fallback)
    base = _monod_column(**opts)
    explicit = _monod_column(**opts, species_atol={'O2': 1e-8, 'NO3': 1e-8, 'OM': 1e-8})

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always', desolver.ReactionFallbackWarning)
        base.solve(verbose=False)
        explicit.solve(verbose=False)

    _assert_histories_equal(base, explicit)
    if fallback:
        assert any(w.category is desolver.ReactionFallbackWarning for w in caught)
        assert base.reaction_solver_stats.last_route.startswith('scipy/')
        assert explicit.reaction_solver_stats.last_route.startswith('scipy/')
    elif ode_method == 'batched_stiff':
        assert _counters(base.reaction_solver_stats) == _counters(explicit.reaction_solver_stats)


# ---------------------------------------------------------------------------
# T3: kernel scale and shape checks in rosenbrock
# ---------------------------------------------------------------------------

def test_t3_factor_and_accept_and_integrate_shapes():
    y = np.array([[0.0], [0.0]])
    trial = np.array([[0.0], [0.0]])
    error = np.array([[1e-7], [1e-10]])
    valid = np.array([True])

    _, accept_loose, _ = rosenbrock._factor_and_accept(
        y, trial, error, valid, rtol=0.0, atol=np.array([[1e-6], [1e-9]]))
    _, accept_tight, _ = rosenbrock._factor_and_accept(
        y, trial, error, valid, rtol=0.0, atol=np.array([[1e-9], [1e-9]]))
    assert accept_loose.tolist() == [True]
    assert accept_tight.tolist() == [False]

    model = Batch(0.1, 0.1, 'batched_stiff', rtol=1e-3, atol=1e-8)
    model.add_species('A', 1.0)
    model.add_species('B', 0.5)
    model.dcdt.update(A='-A', B='-0.5*B')
    _, program, _ = model._batched_program()
    Y0 = np.array([[1.0], [0.5]])

    with pytest.raises(ValueError, match=r"atol must be a scalar or have shape \(2,\)"):
        rosenbrock.integrate(program, Y0, 0.1, {}, rtol=1e-3, atol=np.full(3, 1e-8), max_attempts=64)
    with pytest.raises(ValueError, match=r"atol must be a scalar or have shape \(2,\)"):
        rosenbrock.integrate(program, Y0, 0.1, {}, rtol=1e-3, atol=np.full((2, 1), 1e-8), max_attempts=64)

    scalar_y, scalar_w = rosenbrock.integrate(program, Y0, 0.1, {}, rtol=1e-3, atol=1e-8, max_attempts=64)
    vec_y, vec_w = rosenbrock.integrate(program, Y0, 0.1, {}, rtol=1e-3, atol=np.array([1e-8, 1e-8]), max_attempts=64)
    assert_array_equal(scalar_y, vec_y)
    assert _counters(scalar_w) == _counters(vec_w)


# ---------------------------------------------------------------------------
# T4: effect and backend parity (kills M1, M2)
# ---------------------------------------------------------------------------

def test_t4_effect_and_backend_parity():
    base_opts = dict(rtol=1e-4, atol=1e-9, tend=2.0, dt=0.01,
                     negative_policy='raise', negative_tol=1e-6)
    baseline = _monod_column('numpy', **base_opts)
    baseline.solve(verbose=False)

    np_model = _monod_column('numpy', **base_opts, species_atol={'O2': 1e-6, 'NO3': 1e-6})
    np_model.solve(verbose=False)

    assert np_model.reaction_solver_stats.node_attempts < baseline.reaction_solver_stats.node_attempts * 0.5
    assert float(np_model.O2.concentration.min()) >= -1e-6
    assert np_model.reaction_solver_stats.node_positivity_rejected >= 0

    if not reaction_backend.available():
        return

    c1 = _monod_column('compiled', threads=1, **base_opts, species_atol={'O2': 1e-6, 'NO3': 1e-6})
    c4 = _monod_column('compiled', threads=4, **base_opts, species_atol={'O2': 1e-6, 'NO3': 1e-6})
    c1.solve(verbose=False)
    c4.solve(verbose=False)

    assert _counters(np_model.reaction_solver_stats) == _counters(c1.reaction_solver_stats)
    assert _counters(c1.reaction_solver_stats) == _counters(c4.reaction_solver_stats)
    _assert_histories_equal(c1, c4)
    for name in np_model.species:
        assert_allclose(c1.species[name]['concentration'], np_model.species[name]['concentration'],
                        rtol=1e-6, atol=1e-9)


def test_t4_distinct_species_index_parity():
    """Species index 0 is loose while index 1 is tight (kills M1 atol[0])."""
    _require_backend('compiled')

    def build(backend, atol_b):
        model = Batch(1.0, 0.2, 'batched_stiff', N=4, rtol=1e-3, atol=1e-9,
                      negative_policy='clip', reaction_backend=backend)
        model.add_species('A', [1e-4, 1e-5, 1e-6, 1e-7], atol=1e-5)
        model.add_species('B', [1e-4, 1e-5, 1e-6, 1e-7], atol=atol_b)
        model.dcdt.update(A='-50*A', B='-50*B')
        return model

    np_m = build('numpy', 1e-9)
    comp_m = build('compiled', 1e-9)
    all_loose = build('compiled', 1e-5)
    np_m.solve(verbose=False)
    comp_m.solve(verbose=False)
    all_loose.solve(verbose=False)

    assert _counters(np_m.reaction_solver_stats) == _counters(comp_m.reaction_solver_stats)
    assert comp_m.reaction_solver_stats.node_attempts > all_loose.reaction_solver_stats.node_attempts
    assert comp_m.reaction_solver_stats.node_accepted > all_loose.reaction_solver_stats.node_accepted


# ---------------------------------------------------------------------------
# T5: safety rule (kills M4, M5, M6, M7, M8, M12, M14)
# ---------------------------------------------------------------------------

def _rule_batch(model_policy='raise', species_policy=None, *,
                model_atol=1e-8, species_atol=1e-7, negative_tol=1e-8,
                ode_method='batched_stiff', backend='numpy', streaming=False):
    model = Batch(0.2, 0.1, ode_method, rtol=1e-3, atol=model_atol,
                  negative_policy=model_policy, negative_tol=negative_tol,
                  reaction_backend=backend, streaming=streaming)
    model.add_species('O2', 0.3, negative_policy=species_policy, atol=species_atol)
    model.dcdt['O2'] = '-0.5*O2'
    return model


@pytest.mark.parametrize('backend', BACKENDS)
def test_t5_violation_raises_before_state_change(backend):
    _require_backend(backend)
    model = _rule_batch(backend=backend)
    pattern = r"atol=1e-07 of species 'O2' exceeds negative_tol=1e-08.*negative_tol"

    with pytest.raises(ValueError, match=pattern):
        model.check()
    with pytest.raises(ValueError, match=pattern):
        model.pre_run_methods()
    with pytest.raises(ValueError, match=pattern):
        model.solve(verbose=False)
    assert_array_equal(model.O2.concentration[:, 1], np.zeros(model.N))

    stream = _rule_batch(backend=backend, streaming=True)
    before = stream.profiles['O2'].copy()
    with pytest.raises(ValueError, match=pattern):
        stream.step(0.1)
    assert stream.step_index == 0
    assert_array_equal(stream.profiles['O2'], before)
    assert stream.reaction_solver_stats is None


def test_t5_pre_run_enforces_rule_for_fixed_step_and_before_initial_negative():
    pattern = r"atol=1e-07 of species 'O2' exceeds negative_tol=1e-08.*negative_tol"

    rk4_stream = _rule_batch(ode_method='rk4', streaming=True)
    before = rk4_stream.profiles['O2'].copy()
    with pytest.raises(ValueError, match=pattern):
        rk4_stream.step(0.1)
    assert rk4_stream.step_index == 0
    assert_array_equal(rk4_stream.profiles['O2'], before)

    neg_stream = Batch(0.2, 0.1, 'batched_stiff', rtol=1e-3, atol=1e-8,
                       negative_policy='raise', negative_tol=1e-8, streaming=True)
    neg_stream.add_species('O2', -1.0, atol=1e-7)
    neg_stream.dcdt['O2'] = '-0.5*O2'
    with pytest.raises(ValueError, match=pattern) as exc_info:
        neg_stream.step(0.1)
    assert not isinstance(exc_info.value, NegativeConcentrationError)
    assert neg_stream.step_index == 0


@pytest.mark.parametrize('kwargs', [
    dict(species_atol=1e-7, negative_tol=1e-7),                       # equality ok (M5)
    dict(species_atol=1e-3, negative_tol=None),                       # negative_tol=None ok (M6)
    dict(species_atol=1e-3, negative_tol=0.0),                        # negative_tol=0.0 ok (M12)
    dict(model_policy='clip', species_atol=1e-5, negative_tol=1e-8),  # clip ok (M7)
    dict(model_policy='allow', species_atol=1e-5, negative_tol=1e-8),  # allow ok (M7)
    dict(model_policy='raise', species_policy='clip', species_atol=1e-5, negative_tol=1e-8),  # resolved clip (M8)
    dict(model_policy='raise', model_atol=1e-6, species_atol=None, negative_tol=1e-8),        # model scalar ok (M4)
])
def test_t5_allowed_configurations(kwargs):
    model = _rule_batch(**kwargs)
    model.check()
    model.solve(verbose=False)


def test_t5_resolved_raise_under_clip_model_raises():
    model = _rule_batch(model_policy='clip', species_policy='raise',
                        species_atol=1e-5, negative_tol=1e-8)
    with pytest.raises(ValueError, match=r"atol=1e-05 of species 'O2' exceeds negative_tol=1e-08"):
        model.check()
    with pytest.raises(ValueError, match=r"atol=1e-05 of species 'O2' exceeds negative_tol=1e-08"):
        model.solve(verbose=False)


@pytest.mark.parametrize('ode_method,backend', [
    ('batched_stiff', 'numpy'),
    ('batched_stiff', 'compiled'),
    ('scipy_sequential', 'numpy'),
])
def test_t5_mid_run_mutations_raise_and_rollback(ode_method, backend):
    _require_backend(backend)
    model = _rule_batch(ode_method=ode_method, backend=backend,
                        species_atol=1e-7, negative_tol=1e-6, streaming=True)
    model.step(0.1)
    saved_profile = model.profiles['O2'].copy()
    saved_stats = model.reaction_solver_stats

    model.negative_tol = 1e-8
    with pytest.raises(ValueError, match=r"exceeds negative_tol=1e-08"):
        model.check()
    with pytest.raises(ValueError, match=r"exceeds negative_tol=1e-08"):
        model.step(0.1)
    assert model.step_index == 1
    assert_array_equal(model.profiles['O2'], saved_profile)
    assert model.reaction_solver_stats == saved_stats

    model.species['O2']['negative_policy'] = 'clip'
    model.step(0.1)
    saved_profile = model.profiles['O2'].copy()
    model.species['O2']['negative_policy'] = 'raise'
    with pytest.raises(ValueError, match=r"exceeds negative_tol=1e-08"):
        model.step(0.1)
    assert model.step_index == 2
    assert_array_equal(model.profiles['O2'], saved_profile)

    model.species['O2']['atol'] = 0.0
    with pytest.raises(ValueError, match=r"atol of species 'O2' must be a positive finite number"):
        model.check()
    with pytest.raises(ValueError, match=r"atol of species 'O2' must be a positive finite number"):
        model.step(0.1)
    assert model.step_index == 2
    assert_array_equal(model.profiles['O2'], saved_profile)


# ---------------------------------------------------------------------------
# T6: negative_tol=None uses per-species atol (kills M9)
# ---------------------------------------------------------------------------

def test_t6_negative_tolerance_floor_commit_and_tally():
    model = Batch(1.0, 0.1, 'batched_stiff', N=2, rtol=1e-3, atol=1e-8,
                  negative_policy='raise', negative_tol=None)
    model.add_species('A', [0.0, 0.0], atol=1e-3)
    model.add_species('B', [0.0, 0.0])

    initial = np.array([[0.1, 0.2], [0.1, 0.2]])
    floor = model._positivity_floor(initial)
    assert_allclose(floor, [-(1e-3 + 1e-3 * 0.2), -(1e-8 + 1e-3 * 0.2)], rtol=0, atol=1e-15)

    with pytest.raises(NegativeConcentrationError) as exc_info:
        model._check_negative('reaction', 1, {'A': np.array([-2e-3, 0.0])},
                              {'A': np.array([0.0, 0.0])})
    expected_tol = 1e-3 + 1e-3 * 2e-3
    assert exc_info.value.species == 'A'
    assert exc_info.value.tolerance == pytest.approx(expected_tol)

    clip_model = Batch(1.0, 0.1, 'batched_stiff', N=2, rtol=1e-3, atol=1e-8,
                       negative_policy='clip', negative_tol=None)
    clip_model.add_species('A', [0.0, 0.0], atol=1e-3)
    clip_model.add_species('B', [0.0, 0.0])
    raw = np.array([[-1e-5, -1e-5], [-1e-5, -1e-5]])
    clip_model._commit_negative_policy(1, ('A', 'B'), raw)
    assert clip_model.clamp_count.total == 4
    assert clip_model.clamp_count.beyond_tolerance == 2


def test_t6_column_seed_callable_negative_boundary_honors_species_atol():
    model = Column(1.0, 0.25, 1.0, 0.1, porosity=0.8, rtol=1e-3, atol=1e-8,
                   negative_policy='raise', negative_tol=None)
    model.add_species('A', D=1.0, init_conc=0.0, top=Fixed(lambda t: -1e-5), atol=1e-3)
    assert model.species['A']['atol'] == 1e-3

    with pytest.raises(NegativeConcentrationError) as exc_info:
        model.add_species('B', D=1.0, init_conc=0.0, top=Fixed(lambda t: -1e-2), atol=1e-3)
    assert exc_info.value.species == 'B'
    assert exc_info.value.tolerance == pytest.approx(1e-3 + 1e-3 * 1e-2)
    assert 'B' not in model.species

    with pytest.raises(NegativeConcentrationError) as default_exc:
        model.add_species('C', D=1.0, init_conc=0.0, top=Fixed(lambda t: -1e-5))
    assert default_exc.value.species == 'C'
    assert 'C' not in model.species


# ---------------------------------------------------------------------------
# T7: zero recompiles when changing species or model atol
# ---------------------------------------------------------------------------

def test_t7_compiled_zero_recompiles_on_atol_changes(monkeypatch):
    _require_backend('compiled')
    model = _monod_column('compiled', rtol=1e-3, atol=1e-8, tend=0.2, dt=0.01,
                          negative_policy='raise', negative_tol=1e-6, streaming=True)
    model.step(0.01)

    compiles = 0
    real_compile = reaction_backend._compile_dispatcher

    def counting_compile(*args, **kwargs):
        nonlocal compiles
        compiles += 1
        return real_compile(*args, **kwargs)

    monkeypatch.setattr(reaction_backend, '_compile_dispatcher', counting_compile)

    model.species['O2']['atol'] = 1e-6
    model.step(0.01)
    model.species['NO3']['atol'] = 1e-6
    model.step(0.01)
    model.species['O2'].pop('atol')
    model.step(0.01)
    model.species['OM']['atol'] = 1e-7
    model.step(0.01)
    model.atol = 1e-7
    model.step(0.01)

    assert compiles == 0
    assert model.reaction_solver_stats.last_backend == 'compiled'


# ---------------------------------------------------------------------------
# T8: SciPy layout order and sequential cache key (kills M3, M10, M13)
# ---------------------------------------------------------------------------

def test_t8_scipy_vector_layout_and_scalar_preservation(monkeypatch):
    seen = []
    real_vec = desolver.ode_integrate_vectorized

    def spy_vec(*args, **kwargs):
        seen.append(kwargs.get('atol'))
        return real_vec(*args, **kwargs)

    monkeypatch.setattr(desolver, 'ode_integrate_vectorized', spy_vec)

    for ode_method, fallback in (('scipy', False), ('batched_stiff', True)):
        seen.clear()
        no_field = _monod_column(ode_method=ode_method, fallback=fallback,
                                 tend=0.02, dt=0.02, negative_policy='clip',
                                 negative_tol=None, atol=1e-8)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', desolver.ReactionFallbackWarning)
            no_field.solve(verbose=False)
        assert seen and np.ndim(seen[0]) == 0 and seen[0] == 1e-8

        seen.clear()
        overrides = {'O2': 1e-5, 'NO3': 1e-6, 'OM': 1e-7}
        with_field = _monod_column(ode_method=ode_method, fallback=fallback,
                                   tend=0.02, dt=0.02, negative_policy='clip',
                                   negative_tol=None, atol=1e-8, species_atol=overrides)
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', desolver.ReactionFallbackWarning)
            with_field.solve(verbose=False)
        expected = np.tile([1e-5, 1e-6, 1e-7], with_field.N)
        assert seen and isinstance(seen[0], np.ndarray)
        assert_array_equal(seen[0], expected)


def test_t8_scipy_sequential_vector_and_cache_rebuild(monkeypatch):
    seen = []
    real_create = desolver.create_solver

    def spy_create(*args, **kwargs):
        seen.append(kwargs.get('atol'))
        return real_create(*args, **kwargs)

    monkeypatch.setattr(desolver, 'create_solver', spy_create)

    plain = _monod_column(ode_method='scipy_sequential', tend=0.02, dt=0.02,
                          negative_policy='clip', negative_tol=None, atol=1e-8)
    plain.solve(verbose=False)
    assert len(seen) == 1 and np.ndim(seen[0]) == 0 and seen[0] == 1e-8

    seen.clear()
    model = Batch(0.5, 0.1, 'scipy_sequential', rtol=1e-3, atol=1e-8, negative_policy='clip')
    model.add_species('O2', 0.3, atol=1e-2)
    model.add_species('NO3', 0.05, atol=1e-7)
    model.dcdt.update(O2='-20*O2', NO3='-20*NO3')
    model.solve(verbose=False)
    assert len(seen) == 1
    assert_array_equal(seen[0], np.array([1e-2, 1e-7, 1e-8]))
    first_o2 = model.O2.concentration.copy()

    model.species['O2']['atol'] = 1e-10
    model.solve(verbose=False)
    assert len(seen) == 2
    assert_array_equal(seen[1], np.array([1e-10, 1e-7, 1e-8]))

    fresh = Batch(0.5, 0.1, 'scipy_sequential', rtol=1e-3, atol=1e-8, negative_policy='clip')
    fresh.add_species('O2', 0.3, atol=1e-10)
    fresh.add_species('NO3', 0.05, atol=1e-7)
    fresh.dcdt.update(O2='-20*O2', NO3='-20*NO3')
    fresh.solve(verbose=False)
    assert_array_equal(model.O2.concentration, fresh.O2.concentration)
    assert not np.array_equal(first_o2, model.O2.concentration)

    # Mid-run field change on streaming scipy_sequential invalidates cached solver (kills M10).
    seen.clear()
    stream = Batch(0.5, 0.1, 'scipy_sequential', rtol=1e-3, atol=1e-8,
                   negative_policy='clip', streaming=True)
    stream.add_species('O2', 0.3, atol=1e-2)
    stream.add_species('NO3', 0.05, atol=1e-7)
    stream.dcdt.update(O2='-20*O2', NO3='-20*NO3')
    stream.step(0.1)
    assert len(seen) == 1
    stream.species['O2']['atol'] = 1e-10
    stream.step(0.1)
    assert len(seen) == 2
    assert_array_equal(seen[1], np.array([1e-10, 1e-7, 1e-8]))


# ---------------------------------------------------------------------------
# T9: persistence (pickle, StepState, schema heads, reset, legacy pickle)
# ---------------------------------------------------------------------------

def _streaming_model(kind, backend, *, species_atol=None):
    overrides = species_atol or {}
    if kind == 'batch':
        model = Batch(1.0, 0.05, 'batched_stiff', N=3, rtol=1e-3, atol=1e-9,
                      negative_policy='raise', negative_tol=1e-6,
                      reaction_backend=backend, streaming=True)
        model.add_species('O2', [0.3, 0.1, 0.01], atol=overrides.get('O2'))
        model.add_species('NO3', [0.05, 0.02, 0.005], atol=overrides.get('NO3'))
        model.dcdt.update(O2='-10*O2', NO3='-5*NO3')
        return model
    return _monod_column(backend, rtol=1e-3, atol=1e-9, tend=0.2, dt=0.01,
                         negative_policy='raise', negative_tol=1e-6,
                         streaming=True, species_atol=overrides)


@pytest.mark.parametrize('kind', ['batch', 'column'])
@pytest.mark.parametrize('backend', BACKENDS)
def test_t9_pickle_stepstate_schema_and_reset(kind, backend):
    _require_backend(backend)

    model = _streaming_model(kind, backend, species_atol={'O2': 1e-6, 'NO3': 1e-6})
    assert model._stream_schema()[0] == (2 if kind == 'batch' else 3)
    for _ in range(3):
        model.step(model.dt)

    restored = pickle.loads(pickle.dumps(model))
    assert restored.species['O2']['atol'] == 1e-6
    assert restored.species['NO3']['atol'] == 1e-6

    checkpoint = model.get_state()
    for _ in range(3):
        model.step(model.dt)
        restored.step(restored.dt)
    _assert_profiles_equal(model, restored)

    replayed = _streaming_model(kind, backend, species_atol={'O2': 1e-6, 'NO3': 1e-6})
    replayed.set_state(checkpoint)
    for _ in range(3):
        replayed.step(replayed.dt)
    _assert_profiles_equal(model, replayed)

    model.reset()
    assert model.species['O2']['atol'] == 1e-6
    assert model.species['NO3']['atol'] == 1e-6


def test_t9_legacy_pickle_without_atol_uses_model_atol():
    base = _streaming_model('column', 'numpy')
    with_field = _streaming_model('column', 'numpy', species_atol={'O2': 1e-6})
    restored = pickle.loads(pickle.dumps(with_field))
    del restored.species['O2']['atol']
    for _ in range(3):
        base.step(base.dt)
        restored.step(restored.dt)
    _assert_profiles_equal(base, restored)


# ---------------------------------------------------------------------------
# T10: implicit pH
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('kind', ['batch', 'column'])
def test_t10_implicit_ph_parity_and_ph_exempt_from_rule(kind):
    np_model = _implicit_ph_model(kind, 'numpy', species_atol={'A': 1e-7, 'O2': 1e-7},
                                  atol=1e-8, negative_tol=1e-7)
    np_model.solve(verbose=False)
    assert np.isfinite(np_model.pH.concentration).all()

    # pH has policy 'allow' so an explicit atol > negative_tol on pH never trips D4.
    exempt = _implicit_ph_model(kind, 'numpy', atol=1e-8, negative_tol=1e-8)
    exempt.pre_run_methods()
    exempt.species['pH']['atol'] = 1e-4
    exempt._reaction_atol()

    if not reaction_backend.available():
        return

    comp_model = _implicit_ph_model(kind, 'compiled', species_atol={'A': 1e-7, 'O2': 1e-7},
                                    atol=1e-8, negative_tol=1e-7)
    comp_model.solve(verbose=False)
    assert _counters(np_model.reaction_solver_stats) == _counters(comp_model.reaction_solver_stats)
    assert_allclose(comp_model.pH.concentration, np_model.pH.concentration, atol=1e-9, rtol=0)
    for name in ('A', 'Bg', 'O2'):
        assert_allclose(comp_model.species[name]['concentration'],
                        np_model.species[name]['concentration'], rtol=1e-6, atol=1e-9)
