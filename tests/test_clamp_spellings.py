"""Clamps that the crossing check recognizes in other spellings."""

import numpy as np
import pytest

from porousmedialab import Batch, reaction_backend, reaction_ir, reaction_lowering
from porousmedialab.boundary import NoFlux
from porousmedialab.column import Column

NODES = 11
LINEAR = {
    'ratio': 'k * K * where(Ca > K, Ca / K - 1, 0)',
    'negative constant': 'k * where(Ca + Km > 0, Ca + Km, 0)',
    'factor inside': 'where(Ca > K, k * (Ca - K), 0)',
    'on at the threshold': 'k * where(Ca >= K, Ca - K, 0)',
    'zero first': 'k * where(Ca <= K, 0, Ca - K)',
}
POWERS = {
    'number': 'k * where(Ca > K, (Ca / K - 1)**1.5, 0)',
    'name': 'k * where(Ca > K, (Ca / K - 1)**n, 0)',
}


def _program(rates, *, two_lists, auto=False, dcdt=None, zero_floor=()):
    return reaction_ir.compile_reactions(
        ('Ca', 'Co', 'M'), {}, dict(k=2.0, K=0.5, Km=-0.5, n=1.5), rates,
        dcdt or {'Ca': ' - '.join(['0', *rates]), 'Co': '0', 'M': ' + '.join(rates)}, N=2,
        non_negative_rates=auto, two_lists=two_lists, zero_floor=zero_floor)


def _full_crossings(program, values, constants):
    start, stop = program.ir.crossing_lists[-1]
    arguments, gradients, feeds = program.rhs_jac_crossings(values, constants, np.arange(values.shape[1]))[2:]
    return arguments[start:stop], gradients[start:stop], feeds[:, start:stop]


def _column(rate, k, *, auto=False, backend='numpy', coupling='monolithic', K=None, signed=1, **constants):
    column = Column(1.0, 0.1, 10.0, 1.0, streaming=True, ode_method='batched_stiff', coupling=coupling,
                    reaction_backend=backend, non_negative_rates=auto)
    column.add_species('Ca', theta=1.0, D=1.0, init_conc=1.0, top=NoFlux(), bottom=NoFlux())
    column.add_species('M', theta=1.0, init_conc=0.1, mobile=False)
    K = 1.0 + 0.001 * np.arange(NODES) / NODES if K is None else K
    column.constants.update({'k': k, 'K': K, 'Km': -K, 'n': 1.5, 'w': 0.01, **constants})
    column.rates['B'] = rate
    column.dcdt.update({'Ca': 'w - B', 'M': 'B'} if signed > 0 else {'Ca': 'w + B', 'M': '-B'})
    return column


def _minerals(column, steps=3):
    return np.array([column.step(1.0) and np.array(column.profiles['M']) for _ in range(steps)])


def _within(actual, expected, units):
    assert (np.abs(actual - expected) / (1e-6 + 1e-3 * np.abs(expected))).max() < units


# M after 1, 2 and 3 steps, Radau at 1e-9: nodes 0, 5 and 10.
LINEAR_M = np.array([[0.1277139102, 0.1094625233, 0.1], [0.1555426498, 0.1194625233, 0.1],
                     [0.1833713893, 0.1294625233, 0.1]])
POWER_M = np.array([[0.1278706483, 0.1094625176, 0.1], [0.1558565794, 0.1194625176, 0.1],
                    [0.1838425106, 0.1294625176, 0.1]])


# 1. Every spelling is right in a column. 4.37.0 ends 16 to 28 units off, without a warning.
@pytest.mark.parametrize('auto', (False, True))
@pytest.mark.parametrize('form', LINEAR)
def test_clamp_spellings_in_a_column(form, auto):
    _within(_minerals(_column(LINEAR[form], 1e4, auto=auto))[:, ::5], LINEAR_M, 0.1)


@pytest.mark.parametrize('auto', (False, True))
@pytest.mark.parametrize('form', POWERS)
def test_fractional_powers_in_a_column(form, auto):
    _within(_minerals(_column(POWERS[form], 1e7, auto=auto))[:, ::5], POWER_M, 0.1)


def test_minus_sign_inside_a_clamp():
    _within(_minerals(_column('where(Ca > K, -k * (Ca - K), 0)', 1e4, signed=-1))[:, ::5], LINEAR_M, 0.1)


# 2. One rate that the solver cannot recognize as nonnegative does not switch the hand-written clamps off.
def test_monolithic_watches_automatic_and_written_clamps_together():
    column = _column('k * where(Ca > K, Ca - K, 0)', 1e4, auto=True)
    for name in ('O', 'X'):
        column.add_species(name, theta=1.0, init_conc=1.0, mobile=False)
    column.rates['I'] = 'X * (1 - O / (0.1 + O))'
    column.dcdt['O'] = '-I'
    _within(_minerals(column)[:, ::5], LINEAR_M, 0.1)


# 3. The same in one cell with ROS3. 4.37.0 ends 9 to 11 units off.
@pytest.mark.parametrize('rate, expected, backend', (
    ('k * K * where(Ca > K, Ca / K - 1, 0)', (0.47910266, 0.19050004), 'numpy'),
    ('k * K * where(Ca > K, Ca / K - 1, 0)', (0.47910266, 0.19050004), 'compiled'),
    ('k * where(Ca + Km > 0, Ca + Km, 0)', (0.47910266, 0.19050004), 'numpy'),
    ('k * where(Ca > K, (Ca - K)**1.5, 0)', (0.47910551, 0.19047666), 'numpy')))
def test_clamp_spellings_in_a_batch(rate, expected, backend):
    if backend == 'compiled' and not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    batch = Batch(10.0, 1.0, streaming=True, ode_method='batched_stiff', non_negative_rates=False,
                  reaction_backend=backend)
    for name, value in dict(Ca=0.4, M=0.1, O=1.0).items():
        batch.add_species(name, value)
    batch.constants.update(k=1e5, K=0.5, Km=-0.5)
    batch.rates['B'] = rate
    batch.dcdt.update(Ca='O - 0.3 * Ca - B', M='B', O='-3 * O')
    batch.step(1.0)
    assert batch.reaction_solver_stats.last_backend == backend
    assert batch.reaction_solver_stats.fallback_calls == 0
    _within(np.array([batch.profiles[name][0] for name in ('Ca', 'M')]), np.array(expected), 1.0)


# ROS3 keeps its original clamps because another clamp could make it accept a reverse step.
@pytest.mark.parametrize('first, auto', (('k * where(Ca < K, K - Ca, 0)', False), ('k * (K - Ca)', True)))
def test_ros3_prefers_its_original_clamp_list(first, auto):
    rates = {'R': first, 'B': 'k * K * where(Ca + Km > 0, Ca + Km, 0)'}
    ros3 = _program(rates, two_lists=False, auto=auto)
    values = np.array([[0.375, 0.625], [0.5, 0.5], [0.25, 0.25]])
    constants = dict(k=2.0, K=0.5, Km=-0.5, n=1.5)
    z, slopes, feeds = _full_crossings(ros3, values, constants)
    np.testing.assert_array_equal(z, [[0.25, -0.25]])
    np.testing.assert_array_equal(slopes, [[[-2.0, -2.0], [0.0, 0.0], [0.0, 0.0]]])
    np.testing.assert_array_equal(feeds, [[[-1.0, -1.0]], [[0.0, 0.0]], [[1.0, 1.0]]])
    start, stop = _program(rates, two_lists=True, auto=auto).ir.crossing_lists[-1]
    assert stop - start == 2


def _crossing_values(program, values, constants, backend):
    if backend == 'numpy':
        return program.rhs_jac_crossings(values, constants, np.arange(values.shape[1]))[2:]
    numba = pytest.importorskip('numba')
    lowered = reaction_lowering.lower(program, include_rates=True)
    run, _, _ = reaction_backend._monolithic_dispatcher(numba, lowered)
    evaluate = run.py_func.__globals__['_rhs_jac_crossings']
    size, count = values.shape
    rows = len(program.crossings)
    active, gates = lowered.params(constants, count)
    g, G, D = np.empty((count, rows)), np.empty((count, rows, size)), np.empty((count, size, rows))
    f, J = np.empty(size), np.empty((size, size))
    for cell in range(count):
        evaluate(values[:, cell].copy(), active[:, cell].copy(), gates[:, cell].copy(), f, J, g[cell], G[cell], D[cell])
    return g.T, G.transpose(1, 2, 0), D.transpose(1, 2, 0)


def _crossing_structure(program, start, stop):
    expressions = []
    for op, args, payload in program.ir.nodes:
        expressions.append((op, tuple(expressions[i] for i in args), payload))
    return tuple((expressions[z], tuple((i, expressions[d]) for i, d in gradient),
                  tuple((i, expressions[d]) for i, d in feed))
                 for z, gradient, feed in program.crossings[start:stop])


@pytest.mark.parametrize('backend', ('numpy', 'compiled'))
@pytest.mark.parametrize('rates, auto', (
    pytest.param(dict(R='k * where(Ca > K, Ca / K - 1, 0)', Q='Co - K'), True, id='strict-and-automatic'),
    pytest.param(dict(R='k * where(Ca >= K, Ca / K - 1, 0)', Q='Co - K'), True, id='inclusive-and-automatic'),
    pytest.param(dict(R='where(Ca > K, Ca - K, 0)', Q='where(Co >= K, Co / K - 1, 0)'),
                 False, id='written-only'),
))
def test_monolithic_first_list_preserves_ros3_rows(rates, auto, backend):
    ros3, monolithic = (_program(rates, two_lists=two_lists, auto=auto) for two_lists in (False, True))
    start, stop = monolithic.ir.crossing_lists[0]
    assert len(monolithic.ir.crossing_lists) == 2
    assert (start, stop) == (0, len(ros3.crossings))
    assert _crossing_structure(monolithic, start, stop) == _crossing_structure(ros3, start, stop)
    constants = dict(k=2.0, K=0.5, Km=-0.5, n=1.5)
    for values in (np.array([[0.5, 0.75], [0.5, 0.25], [0.0, 0.25]]),
                   np.array([[0.25, 0.5], [0.75, 0.5], [0.25, 0.0]])):
        expected = _crossing_values(ros3, values, constants, backend)
        z, slopes, feeds = _crossing_values(monolithic, values, constants, backend)
        for actual, old in zip((z[start:stop], slopes[start:stop], feeds[:, start:stop]), expected):
            np.testing.assert_array_equal(actual.view(np.uint64), old.view(np.uint64))


def test_monolithic_first_list_matches_release_4_37_0_at_the_threshold():
    rates = dict(R='k * where(Ca >= K, Ca / K - 1, 0)', Q='Co - K')
    program = _program(rates, two_lists=True, auto=True)
    values = np.array([[0.5, 0.75], [0.5, 0.25], [0.0, 0.25]])
    constants = dict(k=2.0, K=0.5, Km=-0.5, n=1.5)
    g, G, D = program.rhs_jac_crossings(values, constants, np.arange(2))[2:]
    assert program.ir.crossing_lists[0] == (0, 2)
    expected_g = np.array([[0.0, 1.0], [0.0, -0.25]])
    expected_G = np.array([[[4.0, 4.0], [0.0, 0.0], [0.0, 0.0]], [[0.0, 0.0], [1.0, 1.0], [0.0, 0.0]]])
    expected_D = np.array([[[-1.0, -1.0], [-1.0, -1.0]], [[0.0, 0.0], [0.0, 0.0]], [[1.0, 1.0], [1.0, 1.0]]])
    for actual, expected in zip((g[:2], G[:2], D[:, :2]), (expected_g, expected_G, expected_D)):
        np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


@pytest.mark.parametrize('backend', ('numpy', 'compiled'))
def test_minus_before_a_power_matches_a_negative_factor(backend):
    constants = dict(k=2.0, K=0.5, Km=-0.5, n=1.5)
    values = np.array([[0.5, 0.75], [0.5, 0.25], [0.2, 0.2]])
    for two_lists in (False, True):
        implicit, explicit = (_program({'R': f'where(Ca > K, {minus}(Ca - K)**1.5, 0)'}, two_lists=two_lists)
                              for minus in ('-', '-1 * '))
        assert implicit.crossings and explicit.crossings
        left, right = (_crossing_values(p, values, constants, backend) for p in (implicit, explicit))
        for actual, expected in zip(left, right):
            np.testing.assert_array_equal(actual.view(np.uint64), expected.view(np.uint64))


# 5. Only the list changes, not the rates.
@pytest.mark.parametrize('form', [*LINEAR.values(), *POWERS.values()])
def test_clamp_detection_preserves_rates_and_jacobian(monkeypatch, form):
    def expressions(program):
        nodes, key = program.ir.nodes, []
        for op, args, payload in nodes:
            key.append((op, tuple(key[i] for i in args), payload))
        ir = program.ir
        return [key[i] for i in (*ir.rates, *ir.dcdt)], {k: key[i] for k, i in ir.jac.items()}
    watched = _program({'B': form}, two_lists=True)
    monkeypatch.setattr(reaction_ir, '_CROSSING_CONTROL', False)
    assert watched.crossings and expressions(watched) == expressions(_program({'B': form}, two_lists=True))


# 6. The argument is the size of the clamp above the threshold, and has the other sign and a slope below it.
@pytest.mark.parametrize('auto', (False, True))
@pytest.mark.parametrize('form', (
    *LINEAR.values(), *POWERS.values(), 'k * where(Ca <= K, 0, (Ca / K - 1)**1.5)', 'where(K < Ca, -k + k * Ca / K, 0)',
    'where(Ca > K, -k * (Ca / K - 1)**1.5, 0)',
    'where(Ca > 0.6, 5 * Ca - 3, 0)', 'where(Ca * Co > K, k * (Ca * Co / K - 1), 0)',
    'where(Ca > K, (1 - Ca / K) * k, 0)'))
def test_watched_argument_has_the_expected_value_sign_and_slope(form, auto):
    negative = '1 - C' in form or '-k *' in form
    if negative and auto:
        pytest.skip('the automatic clamp sets this rate to 0')
    program = _program({'B': form}, two_lists=True, auto=auto)
    values = np.array([[0.7, 0.4], [0.9, 0.9], [0.2, 0.2]])
    constants = dict(k=2.0, K=0.5, Km=-0.5, n=1.5)
    rhs = program.rhs(values, constants, np.arange(2))
    z, slopes, feeds = _full_crossings(program, values, constants)
    assert len(z) == 1 and (rhs[2, 0] < 0) == negative
    assert z[0, 0] > 0 > z[0, 1] and not rhs[:, 1].any() and np.all(slopes[0, 0] > 0)
    np.testing.assert_allclose(feeds[:, 0, 0] * z[0, 0], rhs[:, 0], rtol=1e-14)


def test_other_exponents_keep_their_check():
    for auto in (False, True):
        program = _program({'B': POWERS['name']}, two_lists=True, auto=auto)
        values = np.array([[0.7, 0.4], [0.9, 0.9], [0.2, 0.2]])
        constants = dict(k=2.0, K=0.5, Km=-0.5, n=2.5)
        rhs = program.rhs(values, constants, np.arange(2))
        z, slopes, _ = _full_crossings(program, values, constants)
        np.testing.assert_array_equal(z[0], rhs[2] if auto else 1.0)
        assert not slopes[0, :, 1].any() and slopes[0, :, 0].any() == auto
    assert not _program({'B': 'k * where(Ca > K, (Ca - K)**2, 0)'}, two_lists=True).crossings


# 7. A named exponent and Km are read in each call: they can change, and hold both signs over the nodes.
@pytest.mark.parametrize('backend', ('numpy', 'compiled'))
def test_exponent_constant_can_change_without_recompilation(backend):
    if backend == 'compiled' and not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    column = _column(POWERS['name'], 1e7, backend=backend, n=2.5)
    literal = _column(POWERS['name'].replace('n', '2.5'), 1e7, backend=backend)
    np.testing.assert_array_equal(_minerals(column), _minerals(literal))
    dispatcher_key = column.__dict__.get('_monolithic_last_dispatcher_key')
    literal = _column(POWERS['name'].replace('n', '1.5'), 1e7, backend=backend)
    for name in column.species:
        literal.species[name]['concentration'][:, 0] = column.profiles[name]
    column.constants['n'] = 1.5
    for expected in _minerals(literal):
        result = column.step(1.0)
        np.testing.assert_array_equal(column.profiles['M'], expected)
        if backend == 'compiled':
            assert dispatcher_key is not None
            assert column._monolithic_last_dispatcher_key == dispatcher_key
            assert result.monolithic_solver_stats.recompiles == 0


def test_threshold_constant_can_vary_by_node():
    K = np.where(np.arange(NODES) < 6, 1.0, -0.5)
    both = _minerals(_column(LINEAR['negative constant'], 1e4, K=K))
    tight = _column(LINEAR['negative constant'], 1e4, K=K)
    tight.rtol, tight.atol = 1e-6, 1e-9
    _within(both, _minerals(tight), 1.0)


# 9. Both backends agree.
@pytest.mark.parametrize('rate, k', ((LINEAR['ratio'], 1e4), (POWERS['name'], 1e7)))
def test_compiled_and_numpy_backends_agree(rate, k):
    if not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    numpy, compiled = (_minerals(_column(rate, k, backend=b)) for b in ('numpy', 'compiled'))
    _within(compiled, numpy, 0.01)


@pytest.mark.parametrize('rate, constants', (
    pytest.param('k * F * where(X > 0.5, (X - 0.5)**1.5, 0)', {}, id='fractional-product'),
    pytest.param('k * (H * where(F + c > H, (F + c) / H - 1, 0) - (c - H))',
                 {'H': 0.5, 'c': 1.0}, id='additive-branch'),
    pytest.param('k * where(X > 0.5, (X - 0.5)**n, 0) * F', {'n': 2.5}, id='named-power-product'),
))
def test_independent_clamp_keeps_its_crossing_in_a_column(rate, constants):
    column = _column(rate, 1e4, **constants)
    column.add_species('X', theta=1.0, init_conc=1.5, mobile=False)
    column.functions['F'] = 'where(Ca > K, Ca - K, 0)'
    column.ode_max_substeps = 256
    _within(_minerals(column)[:, ::5], LINEAR_M, 0.1)


@pytest.mark.parametrize('factor', ('1 - C', 'log(0.5)', 'M + log(0.5)'))
def test_unknown_sign_of_fixed_factor_has_no_crossing(factor):
    column = _column(f'where(Ca > K, ({factor}) * (Ca / K - 1), 0)', 2.0, C=2.0)
    assert not column._compile_reaction_program(column._reaction_dcdt()).crossings


@pytest.mark.usefixtures('older_checks_alone')
@pytest.mark.parametrize('rate, extra_rates, extra_constants, auto, initial_mineral, mineral', (
    pytest.param('k * where(Ca >= K, Ca - K, 0) * where(M >= J, M - J, 0)',
                 {}, {'J': 0.05}, False, 0.25, 0.2497754361, id='legacy-product'),
    pytest.param('Q * where(Ca > K, Ca - K, 0)',
                 {'Q': 'k * M'}, {}, True, 0.2, 0.1999108813, id='nonnegative-auto-wrapper'),
    pytest.param('(1 - phi) * 2 * k * M * where(Ca > K, Ca - K, 0)',
                 {}, {'phi': 0.5}, False, 0.2, 0.1999108813, id='legacy-fixed-factor'),
))
def test_ros3_keeps_the_legacy_product_crossing(rate, extra_rates, extra_constants, auto, initial_mineral, mineral):
    batch = Batch(0.1, 0.1, streaming=True, ode_method='batched_stiff', reaction_backend='numpy',
                  non_negative_rates=auto)
    batch.add_species('Ca', 0.500001, negative_policy='raise')
    batch.add_species('M', initial_mineral, negative_policy='raise')
    batch.constants.update(k=1e8, K=0.5, **extra_constants)
    batch.rates.update(extra_rates, R=rate)
    batch.dcdt.update(Ca='-1 - R', M='R')
    batch.step(0.1)
    assert batch.profiles['M'][0] == pytest.approx(mineral, abs=1e-9)
    assert batch.reaction_solver_stats.node_attempts >= 2


@pytest.mark.parametrize('rate', (
    'where(Ca > K, F * (Ca / K - 1), 0)',
    'where(Ca > K, -(F * (Ca / K - 1)), 0)',
    'where(Ca > K, F * (Ca / K - 1)**n, 0)',
))
def test_new_outer_clamp_does_not_watch_another_clamp_in_its_value(rate):
    inner = 'where(Co > K, Co / K - 1, 0)'
    program = _program({'B': rate.replace('F', inner)}, two_lists=True)
    values = np.array([[0.7, 0.4], [0.9, 0.9], [0.2, 0.2]])
    constants = dict(k=2.0, K=0.5, Km=-0.5, n=1.5)
    _, _, z, slopes, _ = program.rhs_jac_crossings(values, constants, np.arange(2))
    np.testing.assert_allclose(z, [[0.8, 0.8]], rtol=1e-14)
    np.testing.assert_array_equal(slopes[:, 0], 0)


@pytest.mark.parametrize('other', ('A', '2 * A'))
def test_new_crossing_ends_at_a_legacy_clamp(other):
    rates = {'B': '3 * where(Ca > K, Ca / K - 1, 0) / (' + other + ')'}
    rates = {name: rate.replace('A', 'where(Co > K, Co - K, 0)') for name, rate in rates.items()}
    program = _program(rates, two_lists=True)
    values = np.array([[0.7, 0.4], [0.9, 0.8], [0.2, 0.2]])
    constants = dict(k=2.0, K=0.5, Km=-0.5, n=1.5)
    _, _, z, slopes, feeds = program.rhs_jac_crossings(values, constants, np.arange(2))
    np.testing.assert_allclose(z[-1], [1.2, -0.6], rtol=1e-14)
    np.testing.assert_array_equal(slopes[-1, 1], 0)
    scale = 1 if other == 'A' else 2
    np.testing.assert_allclose(feeds[2, -1], 1 / (scale * (values[1] - constants['K'])))


def test_monolithic_keeps_each_signed_ros3_crossing():
    rates = {'B': 'k * where(Ca >= K, Ca - K, 0) * where(Co >= K, Co - K, 0)',
             'R': 'k * where(Ca > K, Ca / K - 1, 0)'}
    values = np.array([[0.7, 0.4], [0.9, 0.8], [0.2, 0.2]])
    constants = dict(k=2.0, K=0.5, Km=-0.5, n=1.5)
    ros3, monolithic = (_program(rates, two_lists=two_lists) for two_lists in (False, True))
    assert 0 < len(ros3.crossings) < len(monolithic.crossings)
    rz, rg, rf = ros3.rhs_jac_crossings(values, constants, np.arange(2))[2:]
    mz, mg, mf = monolithic.rhs_jac_crossings(values, constants, np.arange(2))[2:]
    count = len(ros3.crossings)
    for actual, expected in ((mz[:count], rz), (mg[:count], rg), (mf[:, :count], rf)):
        np.testing.assert_array_equal(actual, expected)


def test_distributed_outer_clamp_is_not_watched():
    inner = 'where(Co > K, Co / K - 1, 0)'
    rate = f'where(Ca > K, {inner} * Ca / K - {inner}, 0)'
    program = _program({'B': rate}, two_lists=True)
    values = np.array([[0.7, 0.4], [0.9, 0.9], [0.2, 0.2]])
    constants = dict(k=2.0, K=0.5, Km=-0.5, n=1.5)
    _, _, z, _, _ = program.rhs_jac_crossings(values, constants, np.arange(2))
    # Both uses of the inner switch cross at Co = K, regardless of Ca.
    np.testing.assert_allclose(z, [[0.8, 0.8], [1.12, 0.64]], rtol=1e-14)


def test_surviving_crossing_in_a_clamp_product_with_a_named_exponent():
    first = 'where(Co > K, Co - K, 0)'
    named = 'where(Ca > K, (Ca / K - 1)**n, 0)'
    program = _program({'B': f'{first} * {named}'}, two_lists=True)
    values = np.array([[0.7, 0.4], [0.9, 0.8], [0.2, 0.2]])
    constants = dict(k=2.0, K=0.5, Km=-0.5, n=1.5)
    z, slopes, feeds = _full_crossings(program, values, constants)
    np.testing.assert_allclose(z[0], [0.4, 0.3], rtol=1e-14)
    np.testing.assert_array_equal(slopes[0, 0], 0)
    np.testing.assert_allclose(feeds[2, 0], [0.4**1.5, 0.0], rtol=1e-14)


@pytest.mark.parametrize('rate, initial, k, offset, expected', (
    pytest.param('kn * F + k * K * F', 0.50000001, 1e8, 0.0, 0.60000001, id='shared-small-first'),
    pytest.param('k * K * F + kn * F', 0.50000001, 1e8, 0.0, 0.60000001, id='shared-large-first'),
    pytest.param('k * where(Ca > K, (Ca / K - 1)**n, 0) + b', 0.5000005, 1e12, 1e-12,
                 0.5995299749, id='square-with-background'),
    pytest.param('k * (where(Ca >= K0, Ca - K0, 0) + (s - t))', 0.50000001, 1e8, 0.0,
                 0.60000001, id='additive-offset'),
))
def test_automatic_crossings_preserve_the_mineral_balance(rate, initial, k, offset, expected):
    column = _automatic_ramp(initial)
    column.add_species('M', theta=1.0, init_conc=0.2, mobile=False)
    if 'F' in rate:
        column.functions['F'] = 'where(Ca > K, Ca / K - 1, 0)'
    column.constants.update(k=k, K=0.5, K0=0.25, kn=100.0, n=2.0, b=offset, s=0.25, t=0.5)
    column.rates['R'] = rate
    column.dcdt.update(X='-1.25', Ca='X - R', M='R')
    column.step(1.0)
    np.testing.assert_allclose(column.profiles['M'], expected, rtol=0, atol=1e-9)


def _automatic_ramp(initial, supply=1.0, *, auto=True):
    column = Column(1.0, 0.5, 2.0, 1.0, streaming=True, ode_method='batched_stiff',
                    coupling='monolithic', reaction_backend='numpy', negative_policy='allow',
                    non_negative_rates=auto, rtol=1e-3, atol=1e-6)
    column.add_species('X', theta=1.0, init_conc=supply, mobile=False)
    column.add_species('Ca', theta=1.0, init_conc=initial, mobile=False)
    return column


@pytest.mark.parametrize('rate, initial, k, expected', (
    pytest.param('u * where(Ca < K, Ca / K - 1, 0)', 0.5 + 0.75 / 67108864, 67108864, 0.46875,
                 id='negative-ratio'),
    pytest.param('k * where(Ca < K, Ca - K, 0)', 0.5 + 0.75 / 67108864, 67108864, 0.46875,
                 id='negative-difference'),
    pytest.param('k * where(Ca > K, (Ca - K)**n, 0) + b', 0.5 + 2**-20, 768, 0.4687490463,
                 id='root-with-background'),
))
def test_automatic_crossings_preserve_the_supply_balance(rate, initial, k, expected):
    column = _automatic_ramp(initial, 16384.0)
    column.constants.update(K=0.5, k=k, u=k / 2, n=0.5, b=0.0)
    column.rates.update(R=rate, P='k * (Ca - K)' if 'Ca < K' in rate else '0')
    column.dcdt.update(X='1', Ca='16384.75 - X - P - R')
    column.step(1.0)
    np.testing.assert_allclose(column.profiles['Ca'], expected, rtol=0, atol=1e-9)
    assert column.monolithic_solver_stats.attempts == 3


def test_two_signed_uses_of_a_clamp_keep_their_feeds():
    clamp = 'where(Ca < K, 1 - Ca / K, 0)'
    rates = {'U': f'k * {clamp}', 'V': f'2 * k * {clamp}'}
    program = _program(rates, two_lists=True, dcdt={'Ca': 'U - V', 'Co': 'U', 'M': 'V'})
    values = np.array([[0.7, 0.4], [0.9, 0.8], [0.2, 0.2]])
    _, _, z, _, feeds = program.rhs_jac_crossings(values, dict(k=2.0, K=0.5, Km=-0.5, n=1.5), np.arange(2))
    np.testing.assert_allclose(z, [[-0.8, 0.4], [-1.6, 0.8]], rtol=1e-14)
    np.testing.assert_array_equal(feeds[:, :, 0], [[1, -1], [1, 0], [0, 1]])


@pytest.mark.parametrize(('two_lists', 'auto'), ((False, False), (True, False), (True, True)))
def test_named_power_in_a_product_keeps_the_watch_of_its_other_use(two_lists, auto):
    constants = dict(k=2.0, K=0.5, J=0.6, n=1.5)
    functions = dict(F='where(Ca > K, (Ca / K - 1)**n, 0)', G='where(Co > J, Co / J - 1, 0)')
    values = np.array([[0.4, 0.7], [0.5, 0.75]])
    for rates in (dict(Q='k * F', P='F * G'), dict(P='F * G', Q='k * F')):
        program = reaction_ir.compile_reactions(
            ('Ca', 'Co'), functions, constants, rates, {'Ca': '-Q', 'Co': '-P'}, N=2,
            two_lists=two_lists, non_negative_rates=auto)
        arguments, _, feeds = _full_crossings(program, values, constants)
        independently_watched = np.all(feeds[0] == -1.0, axis=1)
        assert np.any(independently_watched & (arguments < 0.0).any(axis=1))

@pytest.mark.parametrize(('rate', 'calcium', 'mineral', 'expected'), [
    pytest.param('k * where(Ca >= K, Ca / K - 1, 0)', 0.5, 0.2, [4.0, 0.0, 0.0], id='threshold'),
    pytest.param('k * M * where(Ca > K, Ca / K - 1, 0)', 0.75, 0.0, [0.0, 0.0, 1.0], id='absent-mineral'),
])
def test_monolithic_automatic_arguments_keep_the_gradient_at_zero(rate, calcium, mineral, expected):
    program = _program({'R': rate}, two_lists=True, auto=True, zero_floor=('M',))
    values = np.array([[calcium, calcium], [0.25, 0.75], [mineral, mineral]])
    constants = dict(k=2.0, K=0.5, Km=-0.5, n=1.5)
    arguments, gradients, _ = _full_crossings(program, values, constants)
    np.testing.assert_array_equal(arguments[0], [0.0, 0.0])
    np.testing.assert_array_equal(gradients[0], np.broadcast_to(np.array(expected)[:, None], (3, 2)))


@pytest.mark.parametrize('arm', ('Ca - K', 'Ca / K - 1', '(Ca / K - 1)**n'))
@pytest.mark.parametrize('calcium', (0.25, 0.5), ids=('below-threshold', 'at-threshold'))
def test_monolithic_automatic_arguments_keep_the_open_side(arm, calcium):
    rate = f'k * where(Ca > K, {arm}, 0)'
    rates = {'R': rate, 'Q': 'Co - K'}
    ros3, monolithic = (_program(rates, two_lists=two_lists, auto=True) for two_lists in (False, True))
    values = np.array([[0.75, calcium], [0.25, 0.75], [0.2, 0.2]])
    nodes = np.arange(2)
    for k in (2.31, -1.72):
        constants = dict(k=k, K=0.5, Km=-0.5, n=1.5)
        z, jac, feed = ros3.rhs_jac_crossings(values, constants, nodes)[2:]
        got, grad, actual_feed = _full_crossings(monolithic, values, constants)
        got, grad, actual_feed = got[:len(z)], grad[:len(z)], actual_feed[:, :len(z)]
        open_side = z > 0
        at_threshold = (z == 0) & (values[0] == constants['K'])
        same_value = open_side | at_threshold
        np.testing.assert_array_equal(got[same_value].view(np.uint64), z[same_value].view(np.uint64))
        same_argument = same_value | ((z == 0) & (got == 0))
        np.testing.assert_array_equal(grad.swapaxes(1, 2)[same_argument].view(np.uint64),
                                      jac.swapaxes(1, 2)[same_argument].view(np.uint64))
        np.testing.assert_array_equal(actual_feed.view(np.uint64), feed.view(np.uint64))
        assert np.all(got[~open_side] <= 0)
