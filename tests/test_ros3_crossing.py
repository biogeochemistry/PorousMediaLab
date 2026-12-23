"""Accuracy, retry bounds, and backend parity for automatically clamped rates."""

import ast
from hashlib import sha256
from math import cos, log1p
import pickle

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from benchmarks.benchmark_batched_reactions import build_case
from porousmedialab import Batch, Column, _ros3_numba, reaction_backend, reaction_ir, reaction_lowering, rosenbrock
from tests.test_reaction_lowering import model_program, workload
from tests.test_relu_kink import _s1_batch


RTOL, ATOL = 1e-6, 1e-10
PAIR_REFERENCE = {
    1e6: [1.0107449, 0.494684324, 0.0553156765],
    1e9: [1.01074513, 0.494684552, 0.0553154477],
}


def _require_backend(backend):
    if backend == 'compiled' and not reaction_backend.available():
        pytest.skip('Numba fast extra unavailable')


@pytest.fixture(params=['numpy', 'compiled'])
def backend(request):
    _require_backend(request.param)
    return request.param


def _batch(backend, species, rates, dcdt, constants, *, tend=0.2, dt=0.1, **options):
    kwargs = dict(rtol=RTOL, atol=ATOL, reaction_backend=backend)
    kwargs.update(options)
    model = Batch(tend, dt, ode_method='batched_stiff', **kwargs)
    for name, value in species.items():
        model.add_species(name, value)
    model.constants.update(constants)
    model.rates.update(rates)
    model.dcdt.update(dcdt)
    return model


def _solve(model, names, *, unresolved=0):
    model.solve(verbose=False)
    stats = model.reaction_solver_stats
    assert stats.last_backend == model.reaction_backend
    assert stats.fallback_calls == 0
    if unresolved is not None:
        assert stats.node_crossing_unresolved == unresolved
    return np.array([model.species[n]['concentration'][:, -1] for n in names]), stats


def _off(monkeypatch, build, names):
    with monkeypatch.context() as patch:
        patch.setattr(reaction_ir, '_CROSSING_CONTROL', False)
        return _solve(build(), names)


def _accurate(actual, reference):
    reference = np.asarray(reference)
    assert np.max(np.abs(actual[:, 0] - reference) / (ATOL + RTOL * np.abs(reference))) <= 1.0


def _bitwise(actual, reference):
    assert_array_equal(actual.view(np.uint64), reference.view(np.uint64))


def _attempts(stats):
    return stats.node_accepted, stats.node_rejected, stats.node_positivity_rejected, stats.lu_node_factors


def _backend_parity(model, stats, build, names):
    if model.reaction_backend == 'compiled':
        _, numpy_stats = _solve(build('numpy'), names)
        assert _attempts(stats) == _attempts(numpy_stats)


def _sat(backend, *, ca=0.5 + 5e-13, **options):
    return _batch(backend, {'Ca': ca, 'M': 0.2}, {'Rp': 'k * (Ca - K)', 'Rs': 'Ca / (Ca + 1e-9)'},
                  {'Ca': '-Rp - Rs', 'M': 'Rp'}, {'k': 1e8, 'K': 0.5}, **options)


def _decay(backend, dt):
    return _batch(backend, {'X': 1.0, 'Ca': 0.5, 'M': 0.2},
                  {'Rx': 'X', 'Rp': 'k * (Ca - K)', 'Rs': 'sink * Ca / (Ca + 1e-9)'},
                  {'X': '-Rx', 'Ca': 'Rx - Rp - Rs', 'M': 'Rp'},
                  {'k': 1e8, 'K': 0.5, 'sink': 0.3}, tend=3.0, dt=dt)


def _pair(backend, k, distributed=False):
    mn = 'Rx - Rs - x * Rp + x * Rd' if distributed else 'Rx - Rs - Rp + Rd'
    mineral = 'x * (Rp - Rd)' if distributed else 'Rp - Rd'
    return _batch(backend, {'X': 0.5, 'Mn': 1.0, 'C': 0.5, 'M': 0.05},
                  {'Rx': 'X', 'Rs': 'sink * Mn / (Mn + 1e-6)',
                   'Rp': 'k * (Mn * C / K - 1)', 'Rd': 'k * M * (1 - Mn * C / K)'},
                  {'X': '-Rx', 'Mn': mn, 'C': '-Rp + Rd', 'M': mineral},
                  {'k': k, 'K': 0.5, 'sink': 0.3, **({'x': 1.0} if distributed else {})},
                  tend=1.0, negative_policy='raise')


@pytest.mark.parametrize('case, expected', [
    ('mls', ()), ('vansjo', ()), ('monod', ()), ('signed', ()), ('s1', ('R',)),
    ('pair', ('Rp', 'Rd')), ('sediment', ('R21', 'R21m', 'R22', 'R22m', 'R23', 'R23m')),
])
def test_k1_scope_and_source_identity(monkeypatch, case, expected):
    def build():
        if case in ('mls', 'vansjo', 'sediment'):
            return workload(case)
        if case == 'monod':
            return _batch('numpy', {'A': 1.0}, {'R': 'A / (A + 1)'}, {'A': '-R'}, {})
        if case == 'pair':
            return _pair('numpy', 1e6)
        model = _s1_batch()
        model.non_negative_rates = case != 'signed'
        return model

    enabled = model_program(build())
    with monkeypatch.context() as patch:
        patch.setattr(reaction_ir, '_CROSSING_CONTROL', False)
        disabled = model_program(build())
    assert not disabled.crossings
    model = build()
    arguments = {arg for arg, _, _ in enabled.crossings}
    names = {name for name, index in zip(model.rates, enabled.ir.rates)
             if enabled.ir.nodes[index][0] == 'relu' and enabled.ir.nodes[index][1][0] in arguments}
    assert names == set(expected)
    assert len(enabled.crossings) == len(expected)
    left = reaction_lowering.lower(enabled, include_rates=bool(expected))
    right = reaction_lowering.lower(disabled, include_rates=bool(expected))
    assert left.source == right.source
    assert left.key == right.key
    assert enabled.source == disabled.source
    if not expected:
        template = reaction_backend._selected_source(left)
        assert template == reaction_backend._selected_source(right)
        tableau = {name: getattr(rosenbrock, name) for name in reaction_backend._TABLEAU}
        assert reaction_backend._cache_key(left, template, tableau, None) == (
            reaction_backend._cache_key(right, template, tableau, None))


@pytest.mark.parametrize('policy', ['clip', 'raise'])
def test_k2_trace_reactant_crossing(backend, policy):
    def build(engine):
        return _s1_batch(backend=engine, policy=policy, a0=1e-12, p0=1e-14)
    model = build(backend)
    y, stats = _solve(model, ('A', 'P'))
    assert y[0, 0] <= 1e-10
    assert stats.node_attempts <= 40
    _backend_parity(model, stats, build, ('A', 'P'))


@pytest.mark.parametrize('policy', ['clip', 'raise'])
def test_k3_larger_reactant_is_unchanged(monkeypatch, backend, policy):
    def build(engine):
        return _s1_batch(backend=engine, policy=policy, a0=1e-3)
    model = build(backend)
    y, stats = _solve(model, ('A', 'P'))
    off, off_stats = _off(monkeypatch, lambda: build(backend), ('A', 'P'))
    _bitwise(y, off)
    assert stats == off_stats
    _accurate(y[:1], [6.66667e-4])
    _backend_parity(model, stats, build, ('A', 'P'))


@pytest.mark.parametrize('policy', ['clip', 'raise'])
@pytest.mark.parametrize('excess', [1e-12, 1e-9, 1e-6, 1e-4])
def test_k4_precipitation_only(backend, policy, excess):
    def build(engine):
        return _sat(engine, ca=0.5 * (1 + excess), negative_policy=policy)
    model = build(backend)
    y, stats = _solve(model, ('Ca', 'M'))
    # Exact with a unit sink. The regularized sink changes Ca by < 1e-9.
    delta = 0.5 * excess
    precipitated = delta - log1p(1e8 * delta) / 1e8
    _accurate(y, [0.3 + delta - precipitated, 0.2 + precipitated])
    _backend_parity(model, stats, build, ('Ca', 'M'))


@pytest.mark.parametrize('dt', [0.1, 3.0])
def test_k5_decaying_supply(monkeypatch, backend, dt):
    names = ('Ca', 'M')
    model = _decay(backend, dt)
    y, stats = _solve(model, names)
    _, off = _off(monkeypatch, lambda: _decay(backend, dt), names)
    _accurate(y, [0.211404773, 0.538808159])
    assert stats.node_attempts <= 1.25 * off.node_attempts
    _backend_parity(model, stats, lambda engine: _decay(engine, dt), names)


@pytest.mark.parametrize('k', PAIR_REFERENCE)
@pytest.mark.parametrize('distributed', [False, True], ids=['grouped', 'distributed'])
def test_k6_precipitation_dissolution_takeover(monkeypatch, backend, k, distributed):
    names = ('Mn', 'C', 'M')
    y, stats = _solve(_pair(backend, k, distributed), names)
    _, off = _off(monkeypatch, lambda: _pair(backend, k, distributed), names)
    _accurate(y, PAIR_REFERENCE[k])
    assert stats.node_attempts <= 1.25 * off.node_attempts
    assert stats.lu_node_factors <= 1.25 * off.lu_node_factors


def _chatter(backend):
    model = _batch(backend, {'C': 0.0, 'S': 1.0, 'Ca': 0.5, 'M': 0.2}, {'Rp': 'k * (Ca - K)'},
                   {'C': '-w * S', 'S': 'w * C', 'Ca': 'amp * w * C - Rp', 'M': 'Rp'},
                   {'k': 1e8, 'K': 0.5, 'w': 20.0, 'amp': 0.2}, tend=1.0, dt=0.05)
    for name in ('C', 'S'):
        model.species[name]['negative_policy'] = 'allow'
    return model


def test_k7_chatter_runs_unchanged(monkeypatch, backend):
    names = ('Ca', 'M')
    model = _chatter(backend)
    y, stats = _solve(model, names)
    off, off_stats = _off(monkeypatch, lambda: _chatter(backend), names)
    _bitwise(y, off)
    assert stats.node_attempts == off_stats.node_attempts
    _accurate(y, [0.5 + 0.2 * (cos(20) - 1), 0.2])
    _backend_parity(model, stats, _chatter, names)


@pytest.mark.parametrize('k', [1e8, 1e10])
def test_k7_late_crossing(backend, k):
    model = _batch(backend, {'Ca': 0.5, 'M': 0.2}, {'Rp': 'k * (Ca - K)'},
                   {'Ca': 'X - Rp', 'M': 'Rp'}, {'k': k, 'K': 0.5}, tend=1.0, dt=1.0)
    model.add_species('X', 1.0, negative_policy='allow')
    model.dcdt['X'] = '-1.25'
    y, _ = _solve(model, ('Ca', 'M'))
    _accurate(y, [0.475, 0.6])


@pytest.mark.parametrize('form', ['product', 'square', 'saturation'])
def test_k8_curved_arguments(backend, form):
    if form == 'saturation':
        initial = {'Mn': 1.0 + 1e-9, 'C': 0.5, 'M': 0.2}
        model = _batch(backend, initial, {'R': 'k * (Mn * C / K - 1)'},
                       {'Mn': '-R - 1', 'C': '-R', 'M': 'R'}, {'k': 1e8, 'K': 0.5})
        reference = [0.8, 0.5, 0.2]
    else:
        square = form == 'square'
        initial = {'A': 0.5, 'P': 0.25 * (1 - 1e-9)} if square else {
            'A': 1.0, 'B': 0.5, 'P': 0.5 * (1 - 1e-9)}
        row = {'A': '-R', 'P': 'R + 0.5'} if square else {'A': '-R', 'B': '-R', 'P': 'R + 0.5'}
        argument = 'A * A - P' if square else 'A * B - P'
        model = _batch(backend, initial, {'R': f'k * ({argument})'}, row, {'k': 1e8}, tend=1.0)
        reference = [0.5, 0.75] if square else [1.0, 0.5, 1.0]
    y, _ = _solve(model, initial)
    _accurate(y, reference)


def test_k9_nested_clamps(backend):
    model = _sat(backend)
    model.rates['Ro'] = 'Rp - (-3)'
    model.dcdt.update(Ca='3 - Ro - Rs', M='Ro - 3')
    y, _ = _solve(model, ('Ca', 'M'))
    _accurate(y, [0.3, 0.2])


def _column(method, backend, policy):
    kwargs = dict(rtol=RTOL, atol=ATOL, reaction_backend=backend) if method == 'batched_stiff' else {
        'rtol': 1e-9, 'atol': 1e-13, 'scipy_method': 'LSODA'}
    model = Column(length=10, dx=0.5, tend=1.0, dt=0.1, ode_method=method, negative_policy=policy, **kwargs)
    model.add_species(name='Ca', theta=1.0, D=5.0, init_conc=0.5,
                      bc_top_value=1.0, bc_top_type='dirichlet', bc_bot_value=0.0, bc_bot_type='flux')
    model.add_species(name='M', theta=1.0, init_conc=0.0, mobile=False)
    model.rates.update(Rp='1e8 * (Ca / 0.5 - 1)', Rs='0.3 * Ca')
    model.dcdt.update(Ca='-Rp - Rs', M='Rp')
    return model


@pytest.mark.parametrize('policy', ['clip', 'raise'])
def test_k10_column_matches_lsoda(backend, policy):
    names = ('Ca', 'M')
    y, _ = _solve(_column('batched_stiff', backend, policy), names)
    reference = _column('scipy', backend, policy)
    reference.solve(verbose=False)
    expected = np.array([reference.species[n]['concentration'][:, -1] for n in names])
    assert np.max(np.abs(y - expected)) <= 1e-6


@pytest.mark.parametrize('limit', [0, 1])
def test_k11_exhausted_crossing_budget(monkeypatch, backend, limit):
    def build():
        return _s1_batch(backend=backend, policy='clip', a0=1e-12, p0=1e-14)
    names = ('A', 'P')
    monkeypatch.setattr(rosenbrock, '_CROSSING_LIMIT', limit)
    monkeypatch.setattr(_ros3_numba, 'CROSSING_SOURCE',
                        _ros3_numba.CROSSING_SOURCE.replace('_CROSSING_LIMIT = 24', f'_CROSSING_LIMIT = {limit}'))
    y, stats = _solve(build(), names, unresolved=1)
    if limit == 0:
        off, _ = _off(monkeypatch, build, names)
        _bitwise(y, off)
    else:
        assert (stats.node_accepted, stats.node_rejected) == (17, 1)


def test_k12_failed_takeover_solve(monkeypatch, backend):
    names = ('Mn', 'C', 'M')
    results = []
    for fault in ('nan', 'inf', 'singular'):
        with monkeypatch.context() as patch:
            patch.setattr(reaction_backend, '_STAGE_LU', 'dense')
            if backend == 'numpy':
                def fail(matrix, rhs):
                    if fault == 'singular':
                        raise np.linalg.LinAlgError('singular takeover system')
                    return np.full_like(rhs, float(fault))
                patch.setattr(np.linalg, 'solve', fail)
            else:
                anchor = '    if not _lu(matrix, pivots) or not _solve(matrix, pivots, b):'
                source = _ros3_numba.CROSSING_SOURCE
                assert source.count(anchor) == 1
                injection = '    matrix[:, :] = 0.0\n' if fault == 'singular' else f'    return np.{fault}\n'
                patch.setattr(_ros3_numba, 'CROSSING_SOURCE', source.replace(anchor, injection + anchor))
            y, stats = _solve(_pair(backend, 1e9), names, unresolved=None)
            assert stats.lu_node_factors > stats.node_attempts
            _accurate(y, PAIR_REFERENCE[1e9])
            results.append((y, stats))
    for y, stats in results[1:]:
        _bitwise(y, results[0][0])
        assert stats == results[0][1]


def test_k13_sediment_work_and_endpoints(monkeypatch, backend):
    def build():
        model = build_case('sediment', 20, 'batched_stiff')
        model.reaction_backend = backend
        return model
    model = build()
    y, stats = _solve(model, model.species)
    off, off_stats = _off(monkeypatch, build, model.species)
    _bitwise(y, off)
    assert stats == off_stats


def test_k14_independent_cells_and_threads(backend):
    ca = np.array([0.5 + 5e-13, 0.3, 0.5 + 1e-6, 0.7, 0.5])
    names = ('Ca', 'M')
    y, work = _solve(_sat(backend, ca=ca, N=len(ca)), names)
    cells = [_solve(_sat(backend, ca=value), names) for value in ca]
    _bitwise(y, np.hstack([state for state, _ in cells]))
    assert_array_equal(_attempts(work), np.sum([_attempts(stats) for _, stats in cells], axis=0))
    if backend == 'compiled':
        parallel, parallel_work = _solve(_sat(backend, ca=ca, N=len(ca), reaction_threads=2), names)
        _bitwise(y, parallel)
        assert work == parallel_work


def _implicit(backend, *, dt=0.25, **options):
    model = _batch(backend, {'X': 1.0, 'DIC': 1.0, 'Ca': 1.0, 'M': 0.0},
                   {'Rp': 'k * (Ca * CO3 / K - 1)', 'Rx': '3 * X'},
                   {'X': '-Rx', 'DIC': 'Rx - Rp - ks * CO3', 'Ca': 'Rx - Rp - ks * Ca',
                    'M': 'Rp', 'Bg': '0', 'pH': '0'}, {'k': 1e6, 'K': 0.2, 'ks': 0.3},
                   tend=2.0, dt=dt, ph_coupling='implicit', **options)
    model.add_species('Bg', 1.2, negative_policy='allow')
    model.add_species('pH', 8.0, negative_policy='raise')
    model.add_acid(('CO2', 'HCO3', 'CO3'), (6.2, 10.1), total='DIC')
    model.add_background_charge('Bg')
    return model


@pytest.mark.parametrize('backend, route', [('numpy', None), ('compiled', 'dense'), ('compiled', 'sparse')])
def test_k15_implicit_ph(monkeypatch, backend, route):
    _require_backend(backend)
    if route:
        monkeypatch.setattr(reaction_backend, '_STAGE_LU', route)
    names = ('DIC', 'Ca', 'M', 'pH')
    reference, _ = _solve(_implicit('numpy', dt=0.01, rtol=1e-8, atol=1e-12), names)
    model = _implicit(backend)
    y, _ = _solve(model, names)
    if route:
        lowering = model.dynamic_functions['reaction_lowering'][1]
        assert ('def _try_sparse' in reaction_backend._selected_source(lowering)) == (route == 'sparse')
    _accurate(y, reference[:, 0])


def test_k16_old_stats_pickle_can_continue(backend):
    model = _s1_batch(backend=backend)
    stats = rosenbrock.ReactionSolverStats(calls=2)
    object.__delattr__(stats, 'node_crossing_unresolved')
    old = pickle.loads(pickle.dumps(stats))
    assert old.node_crossing_unresolved == 0
    model._reaction_solver_stats = old
    model._record_reaction_stats(rosenbrock._Work(node_crossing_unresolved=1), 'ros3', None,
                                 np.zeros(1), np.zeros(1))
    assert model.reaction_solver_stats.calls == 3
    assert model.reaction_solver_stats.node_crossing_unresolved == 1


def test_k17_compiled_template_and_constants():
    for source, expected in {
        'SOURCE': 'f4bf06904892c69d69d6cc3d3b5c0e9b7023b479eaae8c7b7fa59806b7978ea4',
        'SPARSE_SOURCE': 'f78d44de5f7925d99aaccb447127f4aa351e4db0a85345ca6e836fddf77c3838',
        'DENSE_ROUTE_SOURCE': 'c36471003d091fecbd0e71ca5fb7c630b83cdfc8275abff1714eb4985b9fb47e',
    }.items():
        assert sha256(getattr(_ros3_numba, source).encode()).hexdigest() == expected
    compile(_ros3_numba.crossing_driver(), '<crossing-driver>', 'exec')
    # Evaluate the constants without importing the optional native engine.
    constants = ast.parse(_ros3_numba.CROSSING_SOURCE)
    constants.body = [node for node in constants.body if isinstance(node, ast.Assign)]
    scope = {'_GAMMA': rosenbrock._GAMMA}
    exec(compile(constants, '<crossing-constants>', 'exec'), scope)
    for name in ('LIMIT', 'MIN_FACTOR', 'MAX_FACTOR', 'TAKEOVER', 'END'):
        constant = f'_CROSSING_{name}'
        assert scope[constant] == getattr(rosenbrock, constant)
