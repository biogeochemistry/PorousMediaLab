"""Tests for the policy-consistent argument floor on 'raise' species (#153)."""

import hashlib
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from porousmedialab import Batch, Column, _argument_floor, desolver, reaction_backend, reaction_ir, reaction_lowering


BACKENDS = ('numpy', 'compiled')


def _require_backend(backend):
    if backend == 'compiled' and not reaction_backend.available():
        pytest.skip('numba not installed')


def _native_rhs(prog, y, constants):
    low = reaction_lowering.lower(prog)
    numba = pytest.importorskip('numba')
    run = reaction_backend._dispatcher(numba, low, False)
    native = run.py_func.__globals__['_rhs']
    params, flags = low.params(constants, prog.size)
    out = np.empty_like(y)
    for i in range(prog.size):
        f = np.empty(y.shape[0])
        native(y[:, i].copy(), params[:, i].copy(), flags[:, i].copy(), f)
        out[:, i] = f
    return out


def _native_rhs_jac(prog, y, constants):
    low = reaction_lowering.lower(prog)
    numba = pytest.importorskip('numba')
    run = reaction_backend._dispatcher(numba, low, False)
    native = run.py_func.__globals__['_rhs_jac']
    params, flags = low.params(constants, prog.size)
    out = np.empty_like(y)
    jac = np.empty((prog.size, y.shape[0], y.shape[0]))
    for i in range(prog.size):
        f = np.empty(y.shape[0])
        native(y[:, i].copy(), params[:, i].copy(), flags[:, i].copy(), f, jac[i])
        out[:, i] = f
    return out, jac


def _s3_batch(ode_method='batched_stiff', backend='numpy', a0=1e-12, policy='raise'):
    b = Batch(tend=20.0, dt=1.0, ode_method=ode_method, rtol=1e-4, atol=1e-8,
              negative_policy=policy, negative_tol=1e-8)
    if ode_method == 'batched_stiff':
        b.reaction_backend = backend
    b.add_species('A', a0)
    b.add_species('C', 1.0)
    b.constants['k'] = 1e10
    b.rates['R'] = 'k * A * C'
    b.dcdt['A'] = '-R'
    b.dcdt['C'] = '-R'
    return b


# T1: AST classification table and byte-identical passthrough (M2, M3, M4, M13)
@pytest.mark.parametrize('expr', [
    'A + 1', 'A - 1', 'k * A', '-A', '+A', 'A / K',
    'A ** 2', 'A ** 1', 'A ** 1.5', 'A ** 0', 'A ** -0.0', 'A ** +2', 'A ** +0', '2 ** A',
    'exp(A)', 'np.exp(A)', 'sin(A)', 'cos(A)', 'tan(A)',
    'abs(A)', 'np.abs(A)', 'np.absolute(A)',
    'where(k > 0, A, 0)', 'np.where(k > 0, 0, A)', '  k * A + 1  ',
])
def test_t1_regular_positions_keep_zero_floor_and_original_text(expr):
    plan = _argument_floor.plan(['A'], ['k', 'K'], {}, {'R': expr}, {'A': '-R'}, {'A'})
    assert plan.zero == frozenset({'A'})
    assert plan.aliases == {}
    assert plan.rates['R'] == expr


@pytest.mark.parametrize('expr', [
    '1 / A', 'K / (K + A)', 'A ** -1', 'A ** 0.5', 'A ** -0.5', 'A ** k',
    'A ** True', 'A ** 1e309',
    'log(A)', 'np.log(A)', 'log10(A)', 'np.log10(A)', 'sqrt(A)', 'np.sqrt(A)',
    'A > 0', 'A >= 0', '~(A > 0)', '(A > 0) & (A < 1)', '(A > 0) | (A < 1)',
    'np.power(A, 2)', 'np.minimum(A, 1)',
    'exp(A, out=None)', 'log(where(k > 0, A, 1))', 'where(A, 1.0, 0.0)',
])
def test_t1_singular_positions_alias_to_positive_floor(expr):
    plan = _argument_floor.plan(['A'], ['k', 'K'], {}, {'R': expr}, {'A': '-R'}, {'A'})
    assert plan.aliases == {'A': '_pml_pos_A'}
    assert '_pml_pos_A' in plan.rates['R']


def test_t1_edge_cases_syntax_fallback_and_singular_rate_in_dcdt():
    bad = _argument_floor.plan(['A'], ['k'], {}, {'R': 'k * ('}, {'A': '-R'}, {'A'})
    assert bad.zero == frozenset() and bad.aliases == {} and bad.rates == {'R': 'k * ('}

    sing_dcdt = _argument_floor.plan(['A'], ['k'], {}, {'R': 'k * A'}, {'A': '-1 / R'}, {'A'})
    assert sing_dcdt.aliases == {'A': '_pml_pos_A'}
    assert sing_dcdt.rates['_pml_pos_R'] == 'k * _pml_pos_A'
    assert sing_dcdt.dcdt['A'] == '-1 / _pml_pos_R'


@pytest.mark.parametrize('functions,constants,expr', [
    ({}, {}, '(lambda x: 1 / (x + A))(0)'),
    ({}, {}, '1.0 / ((A := 2.0) + A)'),
    ({}, {}, '[A for A in [2.0]][0]'),
    ({}, {}, 'len({A for A in [2.0]})'),
    ({}, {}, 'len({0: A for A in [2.0]})'),
    ({}, {}, 'len(tuple(A for A in [2.0]))'),
    ({'exp': 'log'}, {}, 'exp(A)'),
    ({}, {'np': 1}, 'np.exp(A)'),
    ({}, {'np': 1}, 'A / (K + A)'),
    ({'sqrt': 'A'}, {}, 'A / (1 - (sqrt == 1) + A)'),
    ({}, {'exp': 1}, 'A / (1 - (exp == 1) + A)'),
    ({}, {'f': 1}, 'f.g(A)'),
    ({}, {'funcs': 1}, 'funcs[0](A)'),
    ({}, {}, 'where(*[], A, *[1.0, 0.0])'),
    ({}, {}, 'exp(*[A])'),
])
def test_t1_unsafe_lexical_or_shadowed_callee_falls_back_to_legacy(functions, constants, expr):
    plan = _argument_floor.plan(['A'], constants, functions, {'R': expr}, {'A': '-R'}, {'A'})
    assert plan.zero == frozenset()
    assert plan.aliases == {}
    assert plan.rates == {'R': expr}


def test_t1_where_condition_singular_branches_regular():
    plan = _argument_floor.plan(
        ['A'], ['k'], {}, {'R': 'where(A > 0, k * A, 0)'}, {'A': '-R'}, {'A'})
    assert plan.aliases == {'A': '_pml_pos_A'}
    assert plan.rates['R'] == 'where(_pml_pos_A > 0, k * A, 0)'


# T2: function/rate aliases, nested chains, prefix collision (M8)
def test_t2_function_rate_aliases_nested_and_prefix_collision():
    plan = _argument_floor.plan(
        ['Ca', 'CO3'], ['Ksp', 'k'],
        {'Om': 'Ca * CO3 / Ksp'}, {'R': 'k * log10(Om)'},
        {'Ca': '-R', 'CO3': '-R'}, {'Ca', 'CO3'},
    )
    assert plan.aliases == {'Ca': '_pml_pos_Ca', 'CO3': '_pml_pos_CO3'}
    assert plan.functions['_pml_pos_Om'] == '_pml_pos_Ca * _pml_pos_CO3 / Ksp'
    assert plan.rates['R'] == 'k * log10(_pml_pos_Om)'

    plan_rates = _argument_floor.plan(
        ['A'], ['k'], {}, {'R1': 'k * A', 'R2': 'k * R1 / (1 + R1)'}, {'A': '-R2'}, {'A'})
    assert list(plan_rates.rates) == ['R1', '_pml_pos_R1', 'R2']
    assert plan_rates.rates['_pml_pos_R1'] == 'k * _pml_pos_A'
    assert plan_rates.rates['R2'] == 'k * R1 / (1 + _pml_pos_R1)'

    nested = _argument_floor.plan(
        ['A'], [], {'f1': 'A', 'f2': 'f1 + 1'}, {'R': 'log(f2)'}, {'A': '-R'}, {'A'})
    assert nested.functions['_pml_pos_f1'] == '_pml_pos_A'
    assert nested.functions['_pml_pos_f2'] == '_pml_pos_f1 + 1'
    assert nested.rates['R'] == 'log(_pml_pos_f2)'

    collided = _argument_floor.plan(
        ['A', '_pml_pos_x'], ['k'], {}, {'R': 'log(A)'}, {'A': '-R', '_pml_pos_x': '0'}, {'A'})
    assert collided.aliases == {'A': '_pml_pos__A'}
    assert collided.rates['R'] == 'log(_pml_pos__A)'


# T3: shadowed names and _ZERO_FLOOR = False switch (M11)
def test_t3_shadowed_names_and_switch_off(monkeypatch):
    shadowed = _argument_floor.plan(['A'], ['A'], {}, {'R': 'log(A)'}, {'A': '-R'}, {'A'})
    assert shadowed.zero == frozenset() and shadowed.aliases == {} and shadowed.rates == {'R': 'log(A)'}

    with monkeypatch.context() as m:
        m.setattr(_argument_floor, '_ZERO_FLOOR', False)
        off = _argument_floor.plan(['A'], ['k'], {}, {'R': 'log(A)'}, {'A': '-R'}, {'A'})
        assert off.zero == frozenset() and off.aliases == {} and off.rates == {'R': 'log(A)'}

        # The program does not depend on 'raise' when the switch is off.
        model = _s3_batch('batched_stiff', 'numpy', a0=1e-4, policy='clip')
        source_clip = model._batched_program()[1].source
        model.negative_policy = 'raise'
        assert model._batched_program()[1].source == source_clip

        sci = _s3_batch('scipy', a0=1e-4, policy='clip')
        sci._legacy_reaction_function('dydt_vectorized', sci._compile_vectorized_function)
        source_clip = sci.dynamic_functions['dydt_vectorized_str']
        sci.negative_policy = 'raise'
        sci._legacy_reaction_function('dydt_vectorized', sci._compile_vectorized_function)
        assert sci.dynamic_functions['dydt_vectorized_str'] == source_clip


# T4: S3 leak eliminated across routes
@pytest.mark.parametrize('ode_method,backend', [
    ('batched_stiff', 'numpy'), ('batched_stiff', 'compiled'), ('scipy', None),
])
def test_t4_s3_leak_completes_with_exact_stoichiometry(ode_method, backend):
    if backend is not None:
        _require_backend(backend)
    b = _s3_batch(ode_method, backend or 'numpy', a0=1e-12, policy='raise')
    b.solve(verbose=False)
    a_end, c_end = float(b.A.concentration[0, -1]), float(b.C.concentration[0, -1])
    assert a_end >= -1e-8
    assert_allclose(1.0 - c_end, 1e-12 - a_end, rtol=0.0, atol=1e-15)


def test_t4_s3_leak_scipy_sequential_a0_1e9():
    b = _s3_batch('scipy_sequential', a0=1e-9, policy='raise')
    b.solve(verbose=False)
    a_end, c_end = float(b.A.concentration[0, -1]), float(b.C.concentration[0, -1])
    assert a_end >= -1e-8
    assert_allclose(1.0 - c_end, 1e-9 - a_end, rtol=0.0, atol=1e-15)


def test_t4_s3_scipy_sequential_a0_1e12_is_solved_again_with_bdf():
    b = _s3_batch('scipy_sequential', a0=1e-12, policy='raise')
    b.solve(verbose=False)
    assert_allclose(b.C.concentration[0, -1], 1.0, rtol=0.0, atol=1e-10)


@pytest.mark.parametrize('backend', BACKENDS)
def test_t4_column_1d_zero_floor_stops_depleted_drain(backend):
    _require_backend(backend)
    col = Column(length=1.0, dx=0.25, tend=2.0, dt=0.5, ode_method='batched_stiff',
                 rtol=1e-4, atol=1e-8, negative_policy='raise', negative_tol=1e-8)
    col.reaction_backend = backend
    col.add_species(theta=0.5, name='A', D=1e-6, init_conc=np.array([1e-12, 0.0, 0.0, 0.0, 1e-12]),
                    bc_top_value=0.0, bc_top_type='flux', bc_bot_value=0.0, bc_bot_type='flux')
    col.add_species(theta=0.5, name='C', D=1e-6, init_conc=1.0,
                    bc_top_value=0.0, bc_top_type='flux', bc_bot_value=0.0, bc_bot_type='flux')
    col.constants['k'] = 1e10
    col.rates['R'] = 'k * A * C'
    col.dcdt['A'], col.dcdt['C'] = '-R', '-R'
    col.solve(verbose=False)
    a_end = col.A.concentration[:, -1]
    c_end = col.C.concentration[:, -1]
    assert np.all(a_end >= -1e-8)
    assert float(np.max(1.0 - c_end)) < 1e-9


# T5: depleted reactant rates exact zero and finite RHS/J (M3, M4, M8)
@pytest.mark.parametrize('backend', BACKENDS)
def test_t5_depleted_reactant_zero_rate_and_finite_singular_terms(backend):
    _require_backend(backend)
    species, constants, functions = {'A': {}, 'B': {}}, {'k': 2.0, 'K': 0.5}, {'Om': 'A / K'}
    rates = {
        'R_reg': 'k * A * B',
        'R_mon': 'k * A / (K + A)',
        'R_sing': 'k * A * (abs(log(Om)) + 1 / A + A ** 0.5 + A ** -1)',
    }
    dcdt = {'A': '-R_reg - R_mon', 'B': '-R_reg + 0.0 * R_sing'}
    prog = reaction_ir.compile_reactions(
        species, functions, constants, rates, dcdt, N=5, zero_floor={'A'})
    code = desolver.create_vectorized_rate_function(
        species, functions, constants, rates, N=5, non_negative_rates=True, _zero_floor={'A'})
    ns = desolver.expression_namespace(constants)
    exec(code, ns)

    Y = np.vstack([np.array([-1e-9, -0.0, 0.0, 4e-17, 1e-16]), np.ones(5)])
    nodes = np.arange(5)
    f, j = prog.rhs_jac(Y, constants, nodes)
    r_ir, r_gen = prog.rates(Y, constants, nodes), ns['rates_vectorized'](Y)
    assert np.isfinite(f).all() and np.isfinite(j).all()
    for idx in range(3):
        assert r_ir[0][idx] == 0.0 and r_ir[1][idx] == 0.0 and r_ir[2][idx] == 0.0
        assert r_gen[0, idx] == 0.0 and r_gen[1, idx] == 0.0 and r_gen[2, idx] == 0.0
    assert_array_equal(j[0, :, 0], 0.0)
    if backend == 'compiled':
        f_num, j_num = _native_rhs_jac(prog, Y, constants)
        assert np.isfinite(f_num).all() and np.isfinite(j_num).all()
        assert_array_equal(f_num, f)
        assert_array_equal(j_num, j)


# T6: Jacobian FD match, interior tangent, mixed column masks in both orders (M5, M6, M7)
@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('zero_first', [True, False])
def test_t6_jacobian_interior_tangent_and_mixed_column_masks(backend, zero_first):
    _require_backend(backend)
    species, constants = {'A': {}, 'B': {}}, {'k': 3.0, 'K': 0.5}
    rates = {'R': 'k * A / (K + A) * B'}
    dcdt = {'A': '-R', 'B': 'log(A)'} if zero_first else {'A': 'log(A)', 'B': '-R'}
    r_row, l_row = (0, 1) if zero_first else (1, 0)
    prog = reaction_ir.compile_reactions(
        species, {}, constants, rates, dcdt, N=4, zero_floor={'A'})
    nodes = np.arange(4)

    y_reg = np.array([[1e-5, 1e-3, 1e-1, 1.0], [2.0, 2.0, 2.0, 2.0]])
    _, j0 = prog.rhs_jac(y_reg, constants, nodes)
    eps = 1e-8
    for col in (0, 1):
        yp, ym = y_reg.copy(), y_reg.copy()
        yp[col] += eps
        ym[col] -= eps
        fd = (prog.rhs(yp, constants, nodes) - prog.rhs(ym, constants, nodes)) / (2 * eps)
        assert_allclose(j0[:, :, col], fd.T, rtol=1e-6, atol=1e-12)

    y_edge = np.array([[-1e-9, -0.0, 0.0, 4e-17], [2.0, 2.0, 2.0, 2.0]])
    f_edge, j_edge = prog.rhs_jac(y_edge, constants, nodes)
    expected = -3.0 * 2.0 / (0.5 + 1e-16)
    assert_allclose(j_edge[2, r_row, 0], expected, rtol=1e-14, atol=0.0)
    assert_allclose(j_edge[3, r_row, 0], expected, rtol=1e-14, atol=0.0)
    assert_array_equal(j_edge[:, l_row, 0], 0.0)
    assert_array_equal(j_edge[0, :, 0], 0.0)
    if backend == 'compiled':
        f_num, j_num = _native_rhs_jac(prog, y_edge, constants)
        assert_array_equal(f_num, f_edge)
        assert_array_equal(np.signbit(f_num), np.signbit(f_edge))
        assert_array_equal(j_num, j_edge)
        assert_array_equal(np.signbit(j_num), np.signbit(j_edge))


@pytest.mark.parametrize('backend', BACKENDS)
def test_h1_stiff_equilibrium_start_matches_clip_bitwise(backend):
    _require_backend(backend)

    def run(policy, extra_zero=False):
        b = Batch(tend=0.5, dt=0.1, ode_method='batched_stiff', rtol=1e-4, atol=1e-6,
                  negative_policy=policy)
        b.reaction_backend = backend
        b.add_species('Ca', 1.0)
        b.add_species('M', 1.0)
        if extra_zero:
            b.add_species('O2', 0.0)
        b.rates['R_precip'] = '1e6 * (Ca / 1.0 - 1.0)'
        b.rates['R_sink'] = '1.0 * Ca'
        b.dcdt['Ca'] = '-R_precip - R_sink'
        b.dcdt['M'] = 'R_precip'
        if extra_zero:
            b.dcdt['O2'] = '0'
        b.solve(verbose=False)
        return b

    clip_b = run('clip')
    raise_b = run('raise')
    raise_extra = run('raise', extra_zero=True)
    for res in (raise_b, raise_extra):
        assert float(res.M.concentration[0, -1]) == 1.0
        assert_allclose(float(res.Ca.concentration[0, -1]), 0.606523, rtol=1e-5, atol=1e-6)
        assert res.reaction_solver_stats.node_accepted == 5
        assert res.reaction_solver_stats.node_rejected == 0
        assert res.M.concentration.tobytes() == clip_b.M.concentration.tobytes()
        assert res.Ca.concentration.tobytes() == clip_b.Ca.concentration.tobytes()


@pytest.mark.parametrize('backend', BACKENDS)
def test_h2_additive_regular_plus_singular_replenishment_and_non_diff_operands(backend):
    _require_backend(backend)
    b_scipy = Batch(tend=0.1, dt=0.05, ode_method='scipy', rtol=1e-4, atol=1e-6,
                    negative_policy='raise')
    b_stiff = Batch(tend=0.1, dt=0.05, ode_method='batched_stiff', rtol=1e-4, atol=1e-6,
                    negative_policy='raise')
    b_stiff.reaction_backend = backend
    for b in (b_scipy, b_stiff):
        b.add_species('A', 0.0)
        b.rates['Rp'] = '1.0'
        b.rates['R1'] = '2.0 * A / (0.5 + A)'
        b.rates['R2'] = '2.0 * sqrt(A)'
        b.dcdt['A'] = 'Rp - R1 - R2'
        b.solve(verbose=False)
    assert_allclose(b_stiff.A.concentration[0], [0.0, 0.03354278, 0.05432381], rtol=1e-3, atol=1e-5)
    assert_allclose(b_stiff.A.concentration[0], b_scipy.A.concentration[0], rtol=2e-3, atol=1e-5)

    # Non-differentiating A**0 + log(A) and overflowing A + A**-19 must not leak alias tangent.
    species = {'A': {}, 'B': {}, 'C': {}}
    dcdt = {'A': '0', 'B': 'A ** 0 + log(A)', 'C': 'A + A ** -19'}
    prog = reaction_ir.compile_reactions(species, {}, {}, {}, dcdt, N=3, zero_floor={'A'})
    y = np.array([[0.0, 4e-17, 1.0], [1.0, 1.0, 1.0], [1.0, 1.0, 1.0]])
    f, j = prog.rhs_jac(y, {}, np.arange(3))
    assert j[0, 1, 0] == 0.0 and j[1, 1, 0] == 0.0
    assert j[0, 2, 0] == 1.0 and j[1, 2, 0] == 1.0
    assert_allclose(j[2, 1, 0], 1.0, rtol=1e-14, atol=0.0)
    assert_allclose(j[2, 2, 0], -18.0, rtol=1e-14, atol=0.0)
    if backend == 'compiled':
        f_num, j_num = _native_rhs_jac(prog, y, {})
        assert_array_equal(f_num, f)
        assert_array_equal(j_num, j)


# T7: regular-regime bitwise equality with 'clip' (M1)
@pytest.mark.parametrize('ode_method,backend', [
    ('batched_stiff', 'numpy'), ('batched_stiff', 'compiled'),
    ('scipy', None), ('scipy_sequential', None),
])
def test_t7_regular_regime_bitwise_unchanged(ode_method, backend):
    if backend is not None:
        _require_backend(backend)

    def run(policy):
        b = Batch(tend=0.5, dt=0.1, ode_method=ode_method, N=3, negative_policy=policy)
        if ode_method == 'batched_stiff':
            b.reaction_backend = backend
        b.add_species('A', [0.5, 1.0, 1.5])
        b.add_species('B', [0.4, 0.8, 1.2])
        b.constants.update(k=0.2, K=0.1)
        b.rates['R'] = 'k * A / (K + A) * (B ** 0.5) * (1 + 0.01 * abs(log10(A)) + 0.01 * sqrt(B)) * (A > 0)'
        b.dcdt['A'] = '-R'
        b.dcdt['B'] = '-0.5 * R'
        b.solve(verbose=False)
        return b

    clip_b, raise_b = run('clip'), run('raise')
    assert clip_b.A.concentration.tobytes() == raise_b.A.concentration.tobytes()
    assert clip_b.B.concentration.tobytes() == raise_b.B.concentration.tobytes()
    if ode_method == 'scipy':
        assert '1e-16' in clip_b.dynamic_functions['dydt_vectorized_str']
        assert '_pml_pos_' not in clip_b.dynamic_functions['dydt_vectorized_str']


# T8: replenishment from zero (M5, M6)
@pytest.mark.parametrize('backend', BACKENDS)
def test_t8_replenishment_from_zero(backend):
    _require_backend(backend)

    def run(policy):
        b = Batch(tend=0.1, dt=0.01, ode_method='batched_stiff', rtol=1e-4, atol=1e-8,
                  negative_policy=policy, negative_tol=1e-8)
        b.reaction_backend = backend
        b.add_species('X', 0.0)
        b.add_species('S', 1.0)
        b.rates['Rp'], b.rates['Rc'] = '50 * S', '1e7 * X'
        b.dcdt['X'], b.dcdt['S'] = 'Rp - Rc', '-Rp'
        b.solve(verbose=False)
        return b

    clip_b, raise_b = run('clip'), run('raise')
    assert float(raise_b.X.concentration.min()) >= 0.0
    assert raise_b.reaction_solver_stats.node_attempts < clip_b.reaction_solver_stats.node_attempts


# T9: route agreement at depleted state (point layout, sequential, function/rate aliases) + reconstruct_rates()
def test_t9_route_agreement_and_reconstruct_rates():
    b = Batch(tend=2.0, dt=1.0, ode_method='batched_stiff', N=4, rtol=1e-4, atol=1e-8,
              negative_policy='raise', negative_tol=1e-8)
    b.add_species('A', [-1e-10, 0.0, 4e-17, 1e-6])
    b.add_species('C', [1.0, 1.0, 1.0, 1.0])
    b.constants.update(k=1e5, K=0.1)
    b.functions['Om'] = 'A / K'
    b.rates['R1'] = 'k * A * C'
    b.rates['R2'] = 'k * A / (K + A) * C + 0.0 * abs(log(Om)) + 0.0 * R1 / (1 + R1)'
    b.dcdt['A'], b.dcdt['C'] = '-R2', '-R2'

    _, prog, _ = b._batched_program()
    b._compile_vectorized_function()
    b._compile_sequential_functions()
    assert '_pml_pos_Om' in b.dynamic_functions['dydt_vectorized_str']
    assert '_pml_pos_R1' in b.dynamic_functions['dydt_vectorized_str']

    Y = np.array([[-1e-10, 0.0, 4e-17, 1e-6], [1.0, 1.0, 1.0, 1.0]])
    rhs_ir = prog.rhs(Y, b._reaction_constants(), np.arange(4))
    rhs_vec = b.dynamic_functions['dydt_vectorized'](0.0, Y.T.ravel()).reshape(4, 2).T
    rhs_seq = np.column_stack([b.dynamic_functions['dydt'](0.0, Y[:, i]) for i in range(4)])
    assert rhs_vec.tobytes() == rhs_ir.tobytes()
    assert rhs_seq.tobytes() == rhs_ir.tobytes()

    b.solve(verbose=False)
    b.reconstruct_rates()
    conc_end = np.vstack([b.A.concentration[:, -1], b.C.concentration[:, -1]])
    ir_rates = prog.rates(conc_end, b._reaction_constants(), np.arange(4))
    for name, expected in zip(b.rates, ir_rates):
        assert_array_equal(b.estimated_rates[name][:, -1], expected)
    assert b.estimated_rates['R2'][0, -1] == 0.0 and b.estimated_rates['R2'][1, -1] == 0.0


# T10: per-species policy switch invalidates caches on all adaptive routes (M9, M10)
@pytest.mark.parametrize('route', ('scipy', 'scipy_sequential', 'batched_stiff', 'batched_fallback'))
def test_t10_policy_switch_takes_effect_next_step(route):
    ode_method = 'batched_stiff' if route == 'batched_fallback' else route
    b = Batch(tend=10.0, dt=1.0, ode_method=ode_method, streaming=True, non_negative_rates=False,
              rtol=1e-4, atol=1e-8, negative_policy='allow', negative_tol=1e-8)
    b.add_species('A', -1.0)
    b.add_species('C', 1.0, negative_policy='clip')
    b.constants['k'] = 1e-3
    b.rates['R'] = 'k * A * C + 0 * t' if route == 'batched_fallback' else 'k * A * C'
    b.dcdt['A'], b.dcdt['C'] = '0', '-R'

    with warnings.catch_warnings():
        warnings.simplefilter('ignore', desolver.ReactionFallbackWarning)
        if route == 'batched_fallback':
            warnings.simplefilter('ignore', FutureWarning)
            assert b._batched_program()[1] is None
        b.step(1.0)
        c_signed = float(b.state['C'][0])
        assert_allclose(c_signed, np.exp(1e-3), rtol=1e-6)  # 'allow' reads A = -1

        b.species['A']['negative_policy'] = 'clip'
        b.set_state({'A': [-1.0], 'C': [c_signed]})
        b.step(1.0)
        assert float(b.state['C'][0]) == c_signed  # 'clip' reads 0 for A = -1

        b.species['A']['negative_policy'] = 'allow'
        b.set_state({'A': [-1.0], 'C': [c_signed]})
        b.step(1.0)
        assert_allclose(float(b.state['C'][0]), c_signed * np.exp(1e-3), rtol=1e-6)


def test_t11_implicit_ph_alias_follows_rebound_root():
    b = Batch(tend=0.1, dt=0.05, ode_method='batched_stiff', ph_coupling='implicit',
              negative_policy='raise')
    b.add_species('DIC', 1.0)
    b.add_species('Bg', 0.5, negative_policy='allow')
    b.add_species('pH', 7.0, negative_policy='raise')
    b.add_acid(('CO2', 'HCO3', 'CO3'), (6.2, 10.1), total='DIC')
    b.add_background_charge('Bg')
    b.rates['R'] = '0.1 * log(pH)'
    b.dcdt.update(DIC='-R', Bg='0', pH='0')
    _, prog, _ = b._batched_program()
    rate = prog.rates(np.array([[1.0], [0.5], [1e-16]]), b._reaction_constants(), np.arange(1))[0][0]
    assert_allclose(rate, 0.1 * np.log(6.2), rtol=1e-3, atol=0.0)


def test_l1_implicit_ph_reconstruct_rates_matches_ir_when_ph_negative_and_allow_negative_excluded():
    b = Batch(tend=0.1, dt=0.05, ode_method='batched_stiff', ph_coupling='implicit',
              negative_policy='clip', negative_tol=10.0)
    b.add_species('Tracer', 1.0)
    b.add_species('Anion', 2.0)
    b.add_species('pH', -0.3, negative_policy='raise')
    b.add_ion('Anion', -1, read_only=True)
    b.rates['R'] = 'where(pH < 0, 1.0 - pH, 0.0)'
    b.dcdt.update(Tracer='0.0 * R', Anion='0', pH='0')
    b.solve(verbose=False)
    b.reconstruct_rates()
    _, prog, _ = b._batched_program()
    conc_end = np.array([b.species[s]['concentration'][:, -1] for s in b.species])
    expected = prog.rates(conc_end, b._reaction_constants(), np.arange(1))[0]
    assert float(b.pH.concentration[0, -1]) < 0.0
    assert_allclose(b.estimated_rates['R'][:, -1], expected, rtol=1e-14, atol=1e-14)
    assert '_pml_pos_pH' not in b.dynamic_functions['rates_vectorized_str']

    # Defensive subtraction of allow_negative in _floor_plan and reaction_ir._build_ir.
    plan = desolver._floor_plan(['A'], {}, {}, {'R': 'log(A)'}, {'A': '-R'}, {'A'}, {'A'})
    assert plan.zero == frozenset() and plan.aliases == {}
    prog_an = reaction_ir.compile_reactions(
        {'A': {}}, {}, {}, {'R': 'where(A < 0, -A, 0)'}, {'A': '-R'}, N=1,
        allow_negative={'A'}, zero_floor={'A'})
    assert prog_an.rates(np.array([[-2.0]]), {}, np.arange(1))[0][0] == 2.0


def test_l2_desolver_create_functions_accept_none_functions():
    for zero_floor in ((), {'A'}):
        src_ode = desolver.create_ode_function(
            {'A': {}}, None, {'k': 1.0}, {'R': 'k * A'}, {'A': '-R'}, _zero_floor=zero_floor)
        src_vec = desolver.create_vectorized_ode_function(
            {'A': {}}, None, {'k': 1.0}, {'R': 'k * A'}, {'A': '-R'}, 3, _zero_floor=zero_floor)
        src_rate = desolver.create_vectorized_rate_function(
            {'A': {}}, None, {'k': 1.0}, {'R': 'k * A'}, 3, _zero_floor=zero_floor)
        assert 'def f(t, y):' in src_ode
        assert 'def f_vectorized(t, y):' in src_vec
        assert 'def rates_vectorized(conc_2d):' in src_rate


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('o2_val', (0.0, -1e-10))
@pytest.mark.parametrize('variant', ('multiplicative', 'subtractive', 'mixed_clip_raise', 'implicit_ph'))
def test_r2_h1_codependent_stiff_equilibrium_does_not_leak(backend, o2_val, variant):
    _require_backend(backend)

    def run(policy):
        if variant == 'implicit_ph':
            b = Batch(tend=0.5, dt=0.1, ode_method='batched_stiff', rtol=1e-4, atol=1e-6,
                      ph_coupling='implicit', negative_policy=policy, negative_tol=1e-6)
            b.reaction_backend = backend
            b.add_species('M', 1.0)
            b.add_species('O2', o2_val)
            b.add_species('pH', 7.0)
            b.add_species('Anion', 1e-7)
            b.add_ion('Anion', -1, read_only=True)
            b.rates['R_precip'] = '1e6 * (pH - 7.0) * (1.0 - O2)'
            b.rates['R_acid'] = '1e-7 * M'
            b.dcdt.update(M='R_precip', O2='0', pH='0', Anion='R_acid')
        else:
            b = Batch(tend=0.5, dt=0.1, ode_method='batched_stiff', rtol=1e-4, atol=1e-6,
                      negative_policy=policy, negative_tol=1e-6)
            b.reaction_backend = backend
            ca_m_policy = 'clip' if (variant == 'mixed_clip_raise' and policy == 'raise') else None
            b.add_species('Ca', 1.0, negative_policy=ca_m_policy)
            b.add_species('M', 1.0, negative_policy=ca_m_policy)
            b.add_species('O2', o2_val)
            if variant == 'subtractive':
                b.rates['R_precip'] = '1e6 * (Ca / 1.0 - 1.0) - O2'
            else:
                b.rates['R_precip'] = '1e6 * (Ca / 1.0 - 1.0) * (1.0 - O2)'
            b.rates['R_sink'] = '1.0 * Ca'
            b.dcdt.update(Ca='-R_precip - R_sink', M='R_precip', O2='0')
        b.solve(verbose=False)
        return b

    clip_b, raise_b = run('clip'), run('raise')
    assert float(raise_b.M.concentration[0, -1]) == 1.0
    assert raise_b.reaction_solver_stats.node_rejected == 0
    assert raise_b.M.concentration.tobytes() == clip_b.M.concentration.tobytes()
    if variant != 'implicit_ph':
        assert raise_b.Ca.concentration.tobytes() == clip_b.Ca.concentration.tobytes()


@pytest.mark.parametrize('consts,rates', [
    ({'k': '1.0 / A'}, {'R': 'k * A'}),
    ({'k': 'abs(log(A))'}, {'R': 'k * A'}),
    ({'k': 'A'}, {'R': '1.0 / k'}),
])
@pytest.mark.parametrize('ode_method', ('scipy', 'scipy_sequential', 'batched_stiff'))
def test_r2_h2_singular_expression_constants_fall_back_cleanly(monkeypatch, consts, rates, ode_method):
    def run():
        b = Batch(tend=0.2, dt=0.1, ode_method=ode_method, negative_policy='raise')
        b.add_species('A', 0.0)
        b.constants.update(consts)
        b.rates.update(rates)
        b.dcdt['A'] = '-0.0 * R'
        with warnings.catch_warnings():
            warnings.simplefilter('ignore', desolver.ReactionFallbackWarning)
            b.solve(verbose=False)
            b.reconstruct_rates()
        return b

    raise_b = run()
    with monkeypatch.context() as m:
        m.setattr(_argument_floor, '_ZERO_FLOOR', False)
        base_b = run()
    assert float(raise_b.A.concentration[0, -1]) == 0.0
    assert raise_b.A.concentration.tobytes() == base_b.A.concentration.tobytes()
    assert np.isfinite(raise_b.estimated_rates['R']).all()
    assert_array_equal(raise_b.estimated_rates['R'], base_b.estimated_rates['R'])


def test_r2_h2_expression_constants_vectorized_rates_and_regular_zero_floor():
    for consts, rates in (
        ({'k': '1.0 / A'}, {'R': 'k * A'}),
        ({'k': 'abs(log(A))'}, {'R': 'k * A'}),
        ({'k': 'A'}, {'R': '1.0 / k'}),
    ):
        src = desolver.create_vectorized_rate_function(
            {'A': {}}, {}, consts, rates, 2, _zero_floor={'A'})
        ns = desolver.expression_namespace(consts)
        exec(src, ns)
        out = ns['rates_vectorized'](np.array([[0.0, 1.0]]))
        assert np.isfinite(out).all()

    plan_reg = _argument_floor.plan(
        ['A'], {'k': 'A + 2.0', 'm': '0.5'}, {}, {'R': 'k * m * A'}, {'A': '-R'}, {'A'})
    assert plan_reg.zero == frozenset({'A'})
    assert plan_reg.aliases == {}
    src_reg = desolver.create_vectorized_rate_function(
        {'A': {}}, {}, {'k': 'A + 2.0', 'm': '0.5'}, {'R': 'k * m * A'}, 2, _zero_floor={'A'})
    ns_reg = desolver.expression_namespace({'k': 'A + 2.0', 'm': '0.5'})
    exec(src_reg, ns_reg)
    assert ns_reg['rates_vectorized'](np.array([[0.0, 1.0]]))[0] == 0.0


@pytest.mark.parametrize('backend', BACKENDS)
def test_r2_m1_regular_regime_rhs_jac_bitwise_parity_and_t7_k37(backend):
    _require_backend(backend)
    cases = [
        ({'A': {}, 'B': {}}, {'k': 3.0, 'K': 0.5},
         {'R': 'k * A / (K + A) * B'}, {'A': '-R', 'B': '-R'},
         np.array([[1e-15, 1e-6, 0.5, 1.0], [1e-15, 0.2, 1.0, 2.0]])),
        ({'A': {}, 'B': {}}, {'k': 3.7, 'K': 0.1},
         {'R': 'k * A / (K + A) * (B ** 0.5) * (1 + 0.01 * abs(log10(A)) + 0.01 * sqrt(B)) * (A > 0)'},
         {'A': '-R', 'B': '-0.5 * R'},
         np.array([[1e-15, 0.5, 1.0, 1.5], [1e-15, 0.4, 0.8, 1.2]])),
        ({'O2': {}, 'NO3': {}, 'OM': {}}, {'k1': 2.0, 'k2': 1.5, 'KO2': 0.02, 'KNO3': 0.05},
         {'Rox': 'k1 * OM * O2 / (KO2 + O2)',
          'Rden': 'k2 * OM * NO3 / (KNO3 + NO3) * KO2 / (KO2 + O2)'},
         {'O2': '-Rox', 'NO3': '-0.8 * Rden', 'OM': '-Rox - Rden'},
         np.array([[1e-15, 1e-4, 0.1, 0.3], [1e-15, 1e-3, 0.05, 0.2], [1e-15, 0.5, 1.0, 2.0]])),
    ]
    for species, constants, rates, dcdt, y in cases:
        n = y.shape[1]
        nodes = np.arange(n)
        prog_clip = reaction_ir.compile_reactions(species, {}, constants, rates, dcdt, N=n, zero_floor=())
        prog_raise = reaction_ir.compile_reactions(
            species, {}, constants, rates, dcdt, N=n, zero_floor=set(species))
        fc, jc = prog_clip.rhs_jac(y, constants, nodes)
        fr, jr = prog_raise.rhs_jac(y, constants, nodes)
        assert fr.tobytes() == fc.tobytes()
        assert jr.tobytes() == jc.tobytes()
        if backend == 'compiled':
            fc_n, jc_n = _native_rhs_jac(prog_clip, y, constants)
            fr_n, jr_n = _native_rhs_jac(prog_raise, y, constants)
            assert fr_n.tobytes() == fc_n.tobytes()
            assert jr_n.tobytes() == jc_n.tobytes()

    def run_t7(policy):
        b = Batch(tend=0.5, dt=0.1, ode_method='batched_stiff', N=3,
                  rtol=1e-6, atol=1e-10, negative_policy=policy)
        b.reaction_backend = backend
        b.add_species('A', [0.5, 1.0, 1.5])
        b.add_species('B', [0.4, 0.8, 1.2])
        b.constants.update(k=3.7, K=0.1)
        b.rates['R'] = 'k * A / (K + A) * (B ** 0.5) * (1 + 0.01 * abs(log10(A)) + 0.01 * sqrt(B)) * (A > 0)'
        b.dcdt.update(A='-R', B='-0.5 * R')
        b.solve(verbose=False)
        return b

    clip_b, raise_b = run_t7('clip'), run_t7('raise')
    assert clip_b.A.concentration.tobytes() == raise_b.A.concentration.tobytes()
    assert clip_b.B.concentration.tobytes() == raise_b.B.concentration.tobytes()


@pytest.mark.parametrize('ode_method', ('scipy', 'batched_stiff'))
def test_r2_l1_reconstruct_rates_matches_dcdt_only_legacy_fallback(ode_method):
    b = Batch(tend=0.2, dt=0.1, ode_method=ode_method, negative_policy='raise')
    b.add_species('A', 0.0)
    b.add_species('C', 1.0)
    b.constants['k'] = 1e10
    b.rates['R'] = 'k * A * C'
    b.dcdt['A'] = '-R + (lambda x: 0.0)(A)'
    b.dcdt['C'] = '-R'
    with warnings.catch_warnings():
        warnings.simplefilter('ignore', desolver.ReactionFallbackWarning)
        b.solve(verbose=False)
        b.reconstruct_rates()
    assert float(1.0 - b.C.concentration[0, -1]) > 1e-8
    assert b.estimated_rates['R'][0, 0] > 0.0
    assert_allclose(b.estimated_rates['R'][0, 0], 1e10 * desolver.CONCENTRATION_CLIP_MIN, rtol=1e-12)


def test_r2_l2_rates_kernel_preserves_float64_dtype_on_finite_inputs():
    rates = {'R_where': 'where(A + 1 > 0, 1, 0)', 'R_cmp': 'A + 1 > 0'}
    prog_clip = reaction_ir.compile_reactions({'A': {}}, {}, {}, rates, {'A': '0'}, N=2, zero_floor=())
    prog_raise = reaction_ir.compile_reactions({'A': {}}, {}, {}, rates, {'A': '0'}, N=2, zero_floor={'A'})
    y = np.array([[1.0, 2.0]])
    r_clip = prog_clip.rates(y, {}, np.arange(2))
    r_raise = prog_raise.rates(y, {}, np.arange(2))
    for rc, rr in zip(r_clip, r_raise):
        assert rr.dtype == np.float64
        assert rr.dtype == rc.dtype
        assert_array_equal(rr, rc)


def test_r2_n1_huge_integer_exponent_does_not_overflow_at_compile_time():
    big = '1' + '0' * 400
    plan = _argument_floor.plan(['A'], [], {}, {'R': f'A ** {big}'}, {'A': '-R'}, {'A'})
    assert plan.aliases == {'A': '_pml_pos_A'}

    b = Batch(tend=0.2, dt=0.1, ode_method='scipy', negative_policy='raise')
    b.add_species('A', 0.0)
    b.rates['R'] = f'0.0 if True else A ** {big}'
    b.dcdt['A'] = '-R'
    b.solve(verbose=False)
    assert float(b.A.concentration[0, -1]) == 0.0


def test_non_raise_reaction_program_source_byte_identical_and_no_has_nan(monkeypatch):
    species = {'A': {}, 'B': {}}
    constants = {'k': 2.0, 'K': 0.5}
    rates = {'R': 'where(A * B > 0.5, k * A / (K + A), 0.0)'}
    dcdt = {'A': '-R', 'B': '-R'}
    prog_on = reaction_ir.compile_reactions(species, {}, constants, rates, dcdt, N=3, zero_floor=())
    with monkeypatch.context() as m:
        m.setattr(_argument_floor, '_ZERO_FLOOR', False)
        prog_off = reaction_ir.compile_reactions(
            species, {}, constants, rates, dcdt, N=3, zero_floor={'A', 'B'})
    assert prog_on.source == prog_off.source
    assert '_has_nan' not in prog_on.source


@pytest.mark.parametrize('backend', BACKENDS)
def test_lazy_nan_guard_propagates_array_nan_and_inf_minus_inf(backend):
    _require_backend(backend)
    species = {'A': {}, 'B': {}}
    rates = {
        'R_nan': 'where(A * B > 0.5, 2.0 * B, 1.0 * B)',
        'R_inf': 'where((exp(A) - exp(A)) > 0.5, 2.0 * B, 1.0 * B)',
    }
    dcdt = {'A': '-R_nan', 'B': '-R_inf'}
    prog = reaction_ir.compile_reactions(
        species, {}, {}, rates, dcdt, N=3, non_negative_rates=False, zero_floor={'A', 'B'})
    y = np.array([[1.0, np.nan, 1e4], [1.0, 1.0, 1.0]])
    nodes = np.arange(3)
    f, j = prog.rhs_jac(y, {}, nodes)
    r = prog.rates(y, {}, nodes)
    assert np.isfinite(f[:, 0]).all()
    assert np.isfinite(j[0]).all()
    assert np.isnan(f[0, 1])
    assert np.isnan(j[1, 0, 1])
    assert np.isnan(r[0][1])
    assert np.isnan(f[1, 2])
    assert np.isnan(j[2, 1, 1])
    assert np.isnan(r[1][2])
    if backend == 'compiled':
        f_num, j_num = _native_rhs_jac(prog, y, {})
        assert np.isnan(f_num[0, 1])
        assert np.isnan(j_num[1, 0, 1])
        assert np.isnan(f_num[1, 2])
        assert np.isnan(j_num[2, 1, 1])


@pytest.mark.parametrize('backend', BACKENDS)
def test_lazy_nan_guard_propagates_scalar_arithmetic_error(backend):
    _require_backend(backend)
    prog = reaction_ir.compile_reactions(
        {'A': {}}, {}, {'k': 1.0}, {'R': 'where((1.0 / (k - k)) > 0.5, 2.0 * A, 1.0 * A)'},
        {'A': '-R'}, N=2, non_negative_rates=False, zero_floor={'A'})
    y = np.array([[1.0, 2.0]])
    f, j = prog.rhs_jac(y, {'k': 1.0}, np.arange(2))
    r = prog.rates(y, {'k': 1.0}, np.arange(2))
    assert np.isnan(f).all()
    assert np.isnan(j).all()
    assert np.isnan(r[0]).all()
    if backend == 'compiled':
        f_num, j_num = _native_rhs_jac(prog, y, {'k': 1.0})
        assert np.isnan(f_num).all()
        assert np.isnan(j_num).all()


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('expr,consts,sliver_j', [
    ('Rp / (0.5 + B) - (O2 < 1e-3) * B', {'Rp': 1.0}, (-5.0, -1.0)),
    ('sqrt(B) - (O2 < 1e-3) * B', {}, -1.0),
    ('0.1 * (log(B) - (O2 < 1e-3) * B)', {}, -0.1),
    ('0.1 * ((O2 > 1e-3) * B + log(B) - (O2 < 1e-3) * B)', {}, -0.1),
    ('log(B) + (O2 < 1e-3) * B + (O2 < 1e-2) * B', {}, 2.0),
    ('log(B) - where(O2 > 0, (O2 < 1e-3) * B, (O2 < 2e-3) * B)', {}, -1.0),
    ('log(B) - abs(O2 < 1e-3) * B', {}, -1.0),
    ('log(B) - (O2 < 1e-3) * ((O2 < 2e-3) * B)', {}, -1.0),
    ('(log(B) + (O2 < 1e-3) * B) * (O2 < 2e-3)', {}, 1.0),
    ('(log(B) + (O2 < 1e-3) * B) / (O2 < 2e-3)', {}, 1.0),
    ('1.0 - (O2 < 1e-3) * B', {}, -1.0),
    ('(O2 > 1e-3) * B - (O2 < 1e-3) * B', {}, -1.0),
    ('(O2 < 1e-3) * B + (O2 < 1e-2) * B', {}, 2.0),
    ('(O2 < 1e-3) * B / (O2 < 2e-3)', {}, 1.0),
])
def test_r3_h1_boolean_derivatives_regular_and_sliver_parity(backend, expr, consts, sliver_j):
    _require_backend(backend)
    species = {'B': {}, 'O2': {}}
    dcdt = {'B': expr, 'O2': '0'}
    prog_raise = reaction_ir.compile_reactions(
        species, {}, consts, {}, dcdt, N=3, non_negative_rates=False, zero_floor={'B', 'O2'})
    prog_clip = reaction_ir.compile_reactions(
        species, {}, consts, {}, dcdt, N=3, non_negative_rates=False, zero_floor=())
    y = np.array([[0.5, 4e-17, 0.0], [1e-4, 1e-4, 1e-4]])
    nodes = np.arange(3)
    fr, jr = prog_raise.rhs_jac(y, consts, nodes)
    assert np.isfinite(fr).all()
    assert np.isfinite(jr).all()
    # A divisor such as K + B reads 1e-75. A trace of 4e-17 then has the derivative of the written rate.
    assert_allclose(jr[1:, 0, 0], np.broadcast_to(sliver_j, 2), rtol=1e-14, atol=0.0)
    y_reg = np.array([[0.5, 1.0, 2.0], [1e-4, 1e-4, 1e-4]])
    fc, jc = prog_clip.rhs_jac(y_reg, consts, nodes)
    fr_reg, jr_reg = prog_raise.rhs_jac(y_reg, consts, nodes)
    assert_allclose(fr_reg, fc, rtol=1e-14, atol=0.0)
    assert_allclose(jr_reg, jc, rtol=1e-14, atol=0.0)
    if backend == 'compiled':
        fn, jn = _native_rhs_jac(prog_raise, y, consts)
        assert_array_equal(fn, fr)
        assert_array_equal(jn, jr)


@pytest.mark.parametrize('backend', BACKENDS)
def test_r3_l3_rate_alias_relu_clamps_negative_rate_in_singular_position(backend):
    _require_backend(backend)
    b_raise = Batch(tend=0.2, dt=0.1, ode_method='batched_stiff', N=3, negative_policy='raise')
    b_clip = Batch(tend=0.2, dt=0.1, ode_method='batched_stiff', N=3, negative_policy='clip')
    for b in (b_raise, b_clip):
        b.reaction_backend = backend
        b.add_species('A', [0.0, 0.5, 2.0])
        b.constants['k'] = 1.0
        b.rates['R1'] = 'k * (A - 1.0)'
        b.dcdt['A'] = '-1.0 / (1.0 + R1)'
    _, prog_raise, _ = b_raise._batched_program()
    _, prog_clip, _ = b_clip._batched_program()
    b_raise._compile_vectorized_function()
    y_reg = np.array([[0.5, 1.5, 2.0]])
    y_zero = np.array([[0.0, 0.5, 2.0]])
    nodes = np.arange(3)
    consts = b_raise._reaction_constants()
    fr_reg, jr_reg = prog_raise.rhs_jac(y_reg, consts, nodes)
    fc_reg, jc_reg = prog_clip.rhs_jac(y_reg, consts, nodes)
    assert fr_reg.tobytes() == fc_reg.tobytes()
    assert jr_reg.tobytes() == jc_reg.tobytes()
    fr_zero, jr_zero = prog_raise.rhs_jac(y_zero, consts, nodes)
    rhs_scipy = b_raise.dynamic_functions['dydt_vectorized'](0.0, y_zero.T.ravel()).reshape(3, 1).T
    assert fr_zero.tobytes() == rhs_scipy.tobytes()
    assert_allclose(fr_zero[0], [-1.0, -1.0, -0.5], rtol=1e-14, atol=0.0)
    if backend == 'compiled':
        fn, jn = _native_rhs_jac(prog_raise, y_zero, consts)
        assert_array_equal(fn, fr_zero)
        assert_array_equal(jn, jr_zero)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('poison_index', (0, 1))
def test_r3_l4_isolated_single_operand_nan_kills_x16(backend, poison_index):
    _require_backend(backend)
    species = {'A': {}, 'B': {}}
    rates = {
        'R1': 'where(A * 2.0 > 0.5, 1.0, 0.0)',
        'R2': 'where(B * 2.0 > 0.5, 1.0, 0.0)',
    }
    prog = reaction_ir.compile_reactions(
        species, {}, {}, rates, {'A': '-R1', 'B': '-R2'},
        N=2, non_negative_rates=False, zero_floor={'A', 'B'})
    y = np.array([[1.0, 1.0], [1.0, 1.0]])
    y[poison_index, 1] = np.nan
    nodes = np.arange(2)
    f_rhs = prog.rhs(y, {}, nodes)
    f_jac, _ = prog.rhs_jac(y, {}, nodes)
    other = 1 - poison_index
    assert np.isnan(f_rhs[poison_index, 1])
    assert np.isnan(f_jac[poison_index, 1])
    assert np.isfinite(f_rhs[other, 1])
    assert np.isfinite(f_jac[other, 1])
    if backend == 'compiled':
        fn_rhs = _native_rhs(prog, y, {})
        fn_jac, _ = _native_rhs_jac(prog, y, {})
        assert np.isnan(fn_rhs[poison_index, 1]) and np.isfinite(fn_rhs[other, 1])
        assert np.isnan(fn_jac[poison_index, 1]) and np.isfinite(fn_jac[other, 1])


def test_r3_l4_source_emits_lazy_nan_and_relu_zero_gate_fast_paths():
    prog = reaction_ir.compile_reactions(
        {'A': {}}, {}, {'k': 2.0},
        {'R': 'where(A * 2.0 > 0.1, k * A, 0.0)'}, {'A': '-R'},
        N=3, non_negative_rates=True, zero_floor={'A'})
    rhs_src, rhs_jac_src, rates_src = prog.source.split('\n\ndef ')
    assert 'if _has_nan(' in rhs_src
    assert 'if _has_nan(' in rhs_jac_src
    assert '_has_nan' not in rates_src
    roots = (*prog.ir.dcdt, *prog.ir.jac.values())
    reachable = reaction_ir._reachable(prog.ir.nodes, roots)
    _, gate_map, _ = reaction_ir._relu_gate_plan(prog.ir.nodes, reachable, roots)
    assert gate_map
    assert all(reaction_ir._is_finite(prog.ir.nodes, g, dedup=True) for g in gate_map)
    assert not any(reaction_ir._is_finite(prog.ir.nodes, g, dedup=False) for g in gate_map)
    y = np.array([[0.0, 1.0, np.nan]])
    f, j = prog.rhs_jac(y, {'k': 2.0}, np.arange(3))
    assert_allclose(f[0, :2], [0.0, -2.0], rtol=1e-14, atol=0.0)
    assert_allclose(j[:2, 0, 0], [0.0, -2.0], rtol=1e-14, atol=0.0)
    assert np.isnan(f[0, 2])


def test_r3_l4_has_nan_heterogeneous_shapes_without_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        assert reaction_ir._has_nan(np.array([1.0, 2.0]), np.array([1.0, 2.0, np.nan])) is True
        assert reaction_ir._has_nan(np.array([1.0, 2.0]), np.array([1.0, 2.0, 3.0])) is False
        assert reaction_ir._has_nan(np.array([1.0, 2.0]), float('nan')) is True
        assert reaction_ir._has_nan(np.array([1.0, 2.0]), 3.0) is False
        assert reaction_ir._has_nan(10 ** 400, np.array([1.0, np.nan])) is True
        assert reaction_ir._has_nan(10 ** 400, np.array([1.0, 2.0])) is False
        assert reaction_ir._has_nan(np.array([True, False]), np.array([1.0, np.nan])) is True
        assert reaction_ir._has_nan(np.array([True, False]), np.array([1.0, 2.0])) is False
        with np.errstate(invalid='ignore'):
            assert reaction_ir._has_nan(np.array([np.inf, -np.inf])) is True


@pytest.mark.parametrize('backend', BACKENDS)
def test_r3_l4_default_non_negative_rates_propagates_nan_through_relu(backend):
    _require_backend(backend)
    prog = reaction_ir.compile_reactions(
        {'A': {}, 'B': {}}, {}, {'k': 2.0},
        {'R': 'k * (A * B - 0.5)'}, {'A': '-R', 'B': '-R'},
        N=2, non_negative_rates=True, zero_floor={'A', 'B'})
    y = np.array([[1.0, np.nan], [1.0, 1.0]])
    nodes = np.arange(2)
    f_rhs = prog.rhs(y, {'k': 2.0}, nodes)
    f_jac, j_jac = prog.rhs_jac(y, {'k': 2.0}, nodes)
    assert np.isfinite(f_rhs[:, 0]).all()
    assert np.isnan(f_rhs[:, 1]).all()
    assert np.isnan(f_jac[:, 1]).all()
    assert np.isnan(j_jac[1, :, 1]).all()
    if backend == 'compiled':
        f_num, j_num = _native_rhs_jac(prog, y, {'k': 2.0})
        assert np.isnan(f_num[:, 1]).all()
        assert np.isnan(j_num[1, :, 1]).all()


def test_r3_l5_unsupported_reaction_diagnostics_preserve_original_expressions():
    with pytest.raises(reaction_ir.UnsupportedReaction) as exc_rate:
        reaction_ir.compile_reactions(
            {'A': {}}, {}, {'k': 1.0}, {'R': 'k * np.minimum(A, 1.0)'}, {'A': '-R'},
            N=1, zero_floor={'A'})
    assert 'k * np.minimum(A, 1.0)' in str(exc_rate.value)
    assert '_pml_pos_' not in str(exc_rate.value)

    with pytest.raises(reaction_ir.UnsupportedReaction) as exc_func:
        reaction_ir.compile_reactions(
            {'A': {}}, {'f': 'np.minimum(A, 1.0)'}, {}, {'R': 'log(f)'}, {'A': '-R'},
            N=1, zero_floor={'A'})
    assert "functions['f']" in str(exc_func.value)
    assert 'np.minimum(A, 1.0)' in str(exc_func.value)
    assert '_pml_pos_' not in str(exc_func.value)

    b_warn = Batch(tend=0.1, dt=0.05, ode_method='batched_stiff', negative_policy='raise')
    b_warn.add_species('A', 1.0)
    b_warn.constants['k'] = 1.0
    b_warn.rates['R'] = 'k * np.minimum(A, 1.0)'
    b_warn.dcdt['A'] = '-R'
    with pytest.warns(desolver.ReactionFallbackWarning) as rec:
        b_warn.solve(verbose=False)
    messages = ' '.join(str(w.message) for w in rec)
    assert 'k * np.minimum(A, 1.0)' in messages
    assert '_pml_pos_' not in messages

    b = Batch(tend=0.1, dt=0.05, ode_method='batched_stiff', ph_coupling='implicit',
              negative_policy='raise')
    b.add_species('A', 1.0)
    b.add_species('Anion', 1e-7)
    b.add_species('pH', 7.0)
    b.add_ion('Anion', -1, read_only=True)
    b.rates['R'] = 'np.minimum(A, 1.0)'
    b.dcdt.update(A='-R', Anion='0', pH='0')
    with pytest.raises(reaction_ir.UnsupportedReaction) as exc_ph:
        b.solve(verbose=False)
    assert 'np.minimum(A, 1.0)' in str(exc_ph.value)
    assert '_pml_pos_' not in str(exc_ph.value)

    # R4-L3: direct compile_reactions() unbound-name diagnostics map synthetic aliases back to user names.
    with pytest.raises(reaction_ir.UnsupportedReaction) as exc_fwd:
        reaction_ir.compile_reactions(
            {'A': {}}, {}, {}, {'R1': 'log(R2)', 'R2': 'A'}, {'A': '-R1'}, N=1, zero_floor={'A'})
    assert "unbound name 'R2'" in str(exc_fwd.value)
    assert '_pml_pos_' not in str(exc_fwd.value)

    with pytest.raises(reaction_ir.UnsupportedReaction) as exc_self:
        reaction_ir.compile_reactions(
            {'A': {}}, {}, {}, {'R1': 'log(R1) + A'}, {'A': '-R1'}, N=1, zero_floor={'A'})
    assert "unbound name 'R1'" in str(exc_self.value)
    assert '_pml_pos_' not in str(exc_self.value)

    with pytest.raises(reaction_ir.UnsupportedReaction) as exc_f2r:
        reaction_ir.compile_reactions(
            {'A': {}}, {'f': 'log(R1)'}, {}, {'R1': 'A'}, {'A': '-f'}, N=1, zero_floor={'A'})
    assert "unbound name 'R1'" in str(exc_f2r.value)
    assert '_pml_pos_' not in str(exc_f2r.value)


@pytest.mark.parametrize('backend', BACKENDS)
def test_relu_gate_parked_negative_and_exact_zero_eq_kills_mr3_h1_le(backend):
    _require_backend(backend)
    prog = reaction_ir.compile_reactions(
        {'A': {}}, {}, {'k': 5.0}, {'R': 'k * A'}, {'A': '-R'},
        N=3, non_negative_rates=True, zero_floor={'A'})
    y = np.array([[-1e-10, 0.0, 0.5]])
    f, j = prog.rhs_jac(y, {'k': 5.0}, np.arange(3))
    assert j[0, 0, 0] == 0.0
    assert j[1, 0, 0] == -5.0
    assert j[2, 0, 0] == -5.0
    # Verify the relu zero-gate predicate uses exact eq (raw_A == 0), not le.
    zero_gates = [
        node for node in prog.ir.nodes
        if node[0] == 'eq' and prog.ir.nodes[node[1][0]] == ('species', (), 0)
        and prog.ir.nodes[node[1][1]] == reaction_ir._ZERO_LIT
    ]
    assert zero_gates
    roots = (*prog.ir.dcdt, *prog.ir.jac.values())
    _, gate_map, _ = reaction_ir._relu_gate_plan(
        prog.ir.nodes, reaction_ir._reachable(prog.ir.nodes, roots), roots)
    assert gate_map
    if backend == 'compiled':
        fn, jn = _native_rhs_jac(prog, y, {'k': 5.0})
        assert_array_equal(fn, f)
        assert_array_equal(jn, j)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('expr,expected_f,expected_j', [
    ('A ** -0.0', [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]),
    ('A ** +0', [1.0, 1.0, 1.0, 1.0], [0.0, 0.0, 0.0, 0.0]),
    ('A ** +1', [0.0, 0.0, 4e-17, 2.0], [0.0, 1.0, 1.0, 1.0]),
    ('A ** +2', [0.0, 0.0, 1.6e-33, 4.0], [0.0, 0.0, 8e-17, 4.0]),
    ('A ** -0.0 + log(A)', [1.0 + np.log(1e-16), 1.0 + np.log(1e-16), 1.0 + np.log(1e-16), 1.0 + np.log(2.0)],
     [0.0, 0.0, 0.0, 0.5]),
    ('A ** +0 + log(A)', [1.0 + np.log(1e-16), 1.0 + np.log(1e-16), 1.0 + np.log(1e-16), 1.0 + np.log(2.0)],
     [0.0, 0.0, 0.0, 0.5]),
])
def test_signed_literal_exponents_base_power_and_compiled_parity(backend, expr, expected_f, expected_j):
    _require_backend(backend)
    prog = reaction_ir.compile_reactions(
        {'A': {}}, {}, {}, {}, {'A': expr},
        N=4, non_negative_rates=False, zero_floor={'A'})
    y = np.array([[-1e-9, 0.0, 4e-17, 2.0]])
    f, j = prog.rhs_jac(y, {}, np.arange(4))
    assert_allclose(f[0], expected_f, rtol=1e-14, atol=0.0)
    assert_allclose(j[:, 0, 0], expected_j, rtol=1e-14, atol=0.0)
    if backend == 'compiled':
        fn, jn = _native_rhs_jac(prog, y, {})
        assert_array_equal(fn, f)
        assert_array_equal(jn, j)


@pytest.mark.parametrize('backend', BACKENDS)
def test_r4_l1_mixed_kind_where_masks_positive_floor_branch(backend):
    _require_backend(backend)
    prog = reaction_ir.compile_reactions(
        {'A': {}, 'B': {}}, {}, {'k': 2.0}, {},
        {'A': 'where(B > 0.5, k * A, log(A))', 'B': '0'},
        N=4, non_negative_rates=False, zero_floor={'A', 'B'})
    nodes = np.arange(4)
    # B = 0 selects singular log(A) branch; kind-1 derivative must be masked on A < 1e-16.
    y_sing = np.array([[0.0, 4e-17, -1e-9, 1.0], [0.0, 0.0, 0.0, 0.0]])
    f_s, j_s = prog.rhs_jac(y_sing, {'k': 2.0}, nodes)
    assert_allclose(j_s[:, 0, 0], [0.0, 0.0, 0.0, 1.0], rtol=1e-14, atol=0.0)
    # B = 1 selects regular k * A branch; kind-0 derivative stays active at A >= 0.
    y_reg = np.array([[0.0, 4e-17, -1e-9, 1.0], [1.0, 1.0, 1.0, 1.0]])
    f_r, j_r = prog.rhs_jac(y_reg, {'k': 2.0}, nodes)
    assert_allclose(j_r[:, 0, 0], [2.0, 2.0, 0.0, 2.0], rtol=1e-14, atol=0.0)
    if backend == 'compiled':
        fns, jns = _native_rhs_jac(prog, y_sing, {'k': 2.0})
        fnr, jnr = _native_rhs_jac(prog, y_reg, {'k': 2.0})
        assert_array_equal(fns, f_s)
        assert_array_equal(jns, j_s)
        assert_array_equal(fnr, f_r)
        assert_array_equal(jnr, j_r)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('expr,expected_j', [
    ('(O2 < 1e-3) * B + (O2 < 1e-2) * B', 2.0),
    ('1.0 - (O2 < 1e-3) * B', -1.0),
    ('(O2 > 1e-3) * B - (O2 < 1e-3) * B', -1.0),
])
def test_r4_l2_clip_policy_boolean_derivative_value_pin(backend, expr, expected_j):
    _require_backend(backend)
    b = Batch(tend=0.2, dt=0.1, ode_method='batched_stiff', N=2, negative_policy='clip')
    b.reaction_backend = backend
    b.add_species('B', [0.5, 1.0])
    b.add_species('O2', [1e-4, 1e-4])
    b.dcdt.update(B=expr, O2='0')
    _, prog, _ = b._batched_program()
    y = np.array([[0.5, 1.0], [1e-4, 1e-4]])
    f, j = prog.rhs_jac(y, b._reaction_constants(), np.arange(2))
    assert_allclose(j[:, 0, 0], [expected_j, expected_j], rtol=1e-14, atol=0.0)
    if backend == 'compiled':
        fn, jn = _native_rhs_jac(prog, y, b._reaction_constants())
        assert_array_equal(fn, f)
        assert_array_equal(jn, j)


@pytest.mark.parametrize('backend', BACKENDS)
def test_r4_m1_sqrt_over_quotient_avoids_zero_div_zero_nan(backend):
    _require_backend(backend)
    # Quotient feeding sqrt must stay unmasked until merge so 0/0 never produces NaN at A < 1e-16.
    consts = {'K': 1.0, 'eps': 1.0 / (1.0 + 1e-16)}
    prog = reaction_ir.compile_reactions(
        {'A': {}}, {}, consts, {},
        {'A': 'A + sqrt(abs(1.0 / (K + A) - eps))'},
        N=4, non_negative_rates=False, zero_floor={'A'})
    y = np.array([[-1e-9, 0.0, 4e-17, 1.0]])
    f, j = prog.rhs_jac(y, consts, np.arange(4))
    assert np.isfinite(f).all()
    assert np.isfinite(j).all()
    assert_allclose(j[:, 0, 0][:3], [0.0, 1.0, 1.0], rtol=1e-14, atol=0.0)
    if backend == 'compiled':
        fn, jn = _native_rhs_jac(prog, y, consts)
        assert_array_equal(fn, f)
        assert_array_equal(jn, j)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('expr,consts,expected_j', [
    ('1.0 / (1.0 + exp(1.0 / A))', {}, [0.0, 0.0, 0.0, 0.0]),
    ('A + 1.0 / (1.0 + exp(1.0 / A))', {}, [0.0, 1.0, 1.0, 1.0]),
    ('A + exp(-exp(1.0 / A))', {}, [0.0, 1.0, 1.0, 1.0]),
    ('exp(-1.0 / (1.0 - 1.0 / (1.0 + A)))', {}, [0.0, 0.0, 0.0, 0.0]),
    ('1.0 / (1.0 + 1.0 / (1.0 - 1.0 / (1.0 + A)))', {}, [0.0, 0.0, 0.0, 0.0]),
    ('1.0 / (1.0 + (1.0 / A) ** 21)', {}, [0.0, 0.0, 0.0, 0.0]),
    ('A + (1.0000001 / (1.0 + A)) ** 70', {}, [0.0, 1.0, 1.0, 1.0 - 70 * 1.0000001 ** 70]),
    ('A + 1.0 / (1.0 + exp(1.0 / (1.0 + A)))', {}, [0.0, 1.0, 1.0, 1.0 + np.e / (1.0 + np.e) ** 2]),
    ('A + exp(log(1.0 - 1.0 / (1.0 + A)))', {}, [0.0, 1.0, 1.0, 1.0]),
    ('A + exp(log10(1.0 - 1.0 / (1.0 + A)))', {}, [0.0, 1.0, 1.0, 1.0]),
    ('A + 1.0 / (1.0 + abs(tan(1.0 / (1.0 + A))))', {},
     [0.0, 1.0, 1.0, 1.0 + (1.0 + np.tan(1.0) ** 2) / (1.0 + np.tan(1.0)) ** 2]),
    ('A + abs(1.0 / (K + A) - eps) ** 0.5', {'K': 1.0, 'eps': 1.0 / (1.0 + 1e-16)}, [0.0, 1.0, 1.0, 1.0]),
    ('A + abs(1.0 / (K + A) - eps) ** e', {'K': 1.0, 'eps': 1.0 / (1.0 + 1e-16), 'e': 0.5}, [0.0, 1.0, 1.0, 1.0]),
    ('A + (1.0 / (K + A)) ** 1', {'K': 1.0}, [0.0, 1.0, 1.0, 0.0]),
    ('A + (1.0 / (K + A)) ** 0', {'K': 1.0}, [0.0, 1.0, 1.0, 1.0]),
])
def test_r5_m1_default_deny_unsafe_mask_consumers_finite_jacobian(backend, expr, consts, expected_j):
    _require_backend(backend)
    prog = reaction_ir.compile_reactions(
        {'A': {}}, {}, consts, {}, {'A': expr},
        N=4, non_negative_rates=False, zero_floor={'A'})
    y = np.array([[-1e-9, -0.0, 0.0, 4e-17]])
    f, j = prog.rhs_jac(y, consts, np.arange(4))
    assert np.isfinite(f).all()
    assert np.isfinite(j).all()
    assert_allclose(j[:, 0, 0], expected_j, rtol=1e-14, atol=0.0)
    if backend == 'compiled':
        fn, jn = _native_rhs_jac(prog, y, consts)
        assert_array_equal(fn, f)
        assert_array_equal(jn, j)
        assert_array_equal(np.signbit(fn), np.signbit(f))
        assert_array_equal(np.signbit(jn), np.signbit(j))


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('expr', [
    'A + log(1.0 - 1.0 / (1.0 + A))',
    'A + log10(1.0 - 1.0 / (1.0 + A))',
])
def test_r5_m1_log_over_quotient_keeps_finite_jacobian(backend, expr):
    _require_backend(backend)
    prog = reaction_ir.compile_reactions(
        {'A': {}}, {}, {}, {}, {'A': expr},
        N=4, non_negative_rates=False, zero_floor={'A'})
    y = np.array([[-1e-9, -0.0, 0.0, 4e-17]])
    f, j = prog.rhs_jac(y, {}, np.arange(4))
    assert np.isfinite(j).all()
    assert_allclose(j[:, 0, 0], [0.0, 1.0, 1.0, 1.0], rtol=1e-14, atol=0.0)
    if backend == 'compiled':
        fn, jn = _native_rhs_jac(prog, y, {})
        assert_array_equal(fn, f)
        assert_array_equal(jn, j)


@pytest.mark.parametrize('backend', BACKENDS)
def test_r5_m1_batch_raise_from_zero_completes_without_fallback_warning(backend):
    _require_backend(backend)
    b = Batch(tend=0.5, dt=0.1, ode_method='batched_stiff', negative_policy='raise')
    b.reaction_backend = backend
    b.add_species('A', 0.0)
    b.dcdt['A'] = '0.1 * (1.0 - 1.0 / (1.0 + exp(1.0 / A)))'
    with warnings.catch_warnings():
        warnings.simplefilter('error', desolver.ReactionFallbackWarning)
        b.solve(verbose=False)
    assert np.isfinite(b.A.concentration).all()
    assert float(b.A.concentration[0, -1]) > 0.0


def test_r5_m2_non_raise_nested_bool_where_and_shared_branch_guard_identity():
    # Lowering.key pins of 4.26.0 (a923e296). ReactionProgram.source clips the whole state in one call since 4.35.0.
    p1 = reaction_ir.compile_reactions(
        {'A': {}, 'B': {}, 'C': {}}, {}, {},
        {'R': 'where(where(A > 0, B > 0, C > 0), A, B)'},
        {'A': '-R', 'B': 'R', 'C': '0'}, N=2, zero_floor=())
    l1 = reaction_lowering.lower(p1)
    assert hashlib.sha256(p1.source.encode()).hexdigest() == (
        'b010776cf7d248a747caa2aeeffa0445517b681e9b96f8120ae1dcb27152e344')
    assert l1.key == '3257d9a79eb16ff5ad7f9f0a7ccccaf0af0f40d3856c5da0411f61262fd967a6'

    p2 = reaction_ir.compile_reactions(
        {'A': {}, 'B': {}}, {'f': 'where(B * 2.0 > 1.0, B, 0.0)'}, {},
        {'R': 'where(A > 0, f + A, f + 2.0 * A)'},
        {'A': '-R', 'B': '0'}, N=2, zero_floor=())
    l2 = reaction_lowering.lower(p2)
    assert hashlib.sha256(p2.source.encode()).hexdigest() == (
        '98f815bd705840a901bd1c8e9fe038e8e6b48f846fadb2dc0246b77fbbcc0c00')
    assert l2.key == '5b84162384722856659ae6900ea3ac9ee2a256f33df71150705e29603b54116f'


@pytest.mark.parametrize('ode_method', ('scipy', 'scipy_sequential'))
def test_r5_l1_deep_raise_expression_falls_back_on_recursion_error(ode_method):
    expr = '-' + ' - '.join(['0.001 * A'] * 380)
    plan = _argument_floor.plan(['A'], [], {}, {}, {'A': expr}, {'A'})
    assert plan.zero == frozenset() and plan.aliases == {}
    b = Batch(tend=0.2, dt=0.1, ode_method=ode_method, negative_policy='raise')
    b.add_species('A', 1.0)
    b.dcdt['A'] = expr
    b.solve(verbose=False)
    assert np.isfinite(b.A.concentration).all()


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('zero_floor', ((), {'A', 'B'}))
@pytest.mark.parametrize('expr', [
    'where(where(B > 1.0, log(A - 1.0), 1.0) > 0.0, A, B)',
    'where(where(B > 1.0, log(A - 1.0), 1.0), A, B)',
])
def test_r5_l2_numeric_where_condition_propagates_nan_kills_is_bool_node(backend, zero_floor, expr):
    _require_backend(backend)
    prog = reaction_ir.compile_reactions(
        {'A': {}, 'B': {}}, {}, {}, {}, {'A': expr, 'B': '0'},
        N=2, non_negative_rates=False, zero_floor=zero_floor)
    y = np.array([[0.5, 2.0], [2.0, 2.0]])
    f, j = prog.rhs_jac(y, {}, np.arange(2))
    assert np.isnan(f[0, 0]) and np.isfinite(f[0, 1])
    assert np.isnan(j[0, 0, 0]) and np.isfinite(j[1, 0, 0])
    if backend == 'compiled':
        fn, jn = _native_rhs_jac(prog, y, {})
        assert np.isnan(fn[0, 0]) and fn[0, 1] == f[0, 1]
        assert np.isnan(jn[0, 0, 0]) and jn[1, 0, 0] == j[1, 0, 0]


@pytest.mark.parametrize('backend', BACKENDS)
def test_r5_l2_standalone_alias_only_denominator_value_pin(backend):
    _require_backend(backend)
    consts = {'C': 3.0, 'K': 0.5}
    prog = reaction_ir.compile_reactions(
        {'A': {}, 'B': {}}, {}, consts, {}, {'A': '-C * B / (K + A)', 'B': '0'},
        N=5, non_negative_rates=False, zero_floor={'A', 'B'})
    y = np.array([[-1e-9, -0.0, 0.0, 4e-17, 1.0], [2.0, 2.0, 2.0, 2.0, 2.0]])
    f, j = prog.rhs_jac(y, consts, np.arange(5))
    f_sliv = -6.0 / (0.5 + 1e-16)
    jb_sliv = -3.0 / (0.5 + 1e-16)
    assert_allclose(f[0], [f_sliv, f_sliv, f_sliv, f_sliv, -4.0], rtol=1e-14, atol=0.0)
    assert_allclose(j[:, 0, 0], [0.0, 0.0, 0.0, 24.0, 6.0 / 2.25], rtol=1e-14, atol=0.0)
    assert_allclose(j[:, 0, 1], [jb_sliv, jb_sliv, jb_sliv, jb_sliv, -2.0], rtol=1e-14, atol=0.0)
    if backend == 'compiled':
        fn, jn = _native_rhs_jac(prog, y, consts)
        assert_array_equal(fn, f)
        assert_array_equal(jn, j)
        assert_array_equal(np.signbit(fn), np.signbit(f))
        assert_array_equal(np.signbit(jn), np.signbit(j))


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('species,dcdt', [
    ({'A': {}}, {'A': 'where(log(K) > -10.0, -2.0 * A, -1.0 * A)'}),
    ({'A': {}}, {'A': 'where(log(K) > -10.0, 1.0, 2.0) + 0.0 * A'}),
    ({'A': {}, 'B': {}}, {'A': 'where(log(K) > -10.0, 1.0, 2.0)', 'B': '-B'}),
])
def test_r5_l2_lazy_guard_hoisted_base_guards_on_roots(backend, species, dcdt):
    _require_backend(backend)
    k_arr = np.array([1.0, 2.0, -1.0, 0.5, 3.0])
    prog = reaction_ir.compile_reactions(
        species, {}, {'K': k_arr}, {}, dcdt,
        N=5, non_negative_rates=False, zero_floor=set(species))
    y = np.tile(np.array([[1.0, 0.5, 0.5, 0.0, 4e-17]]), (len(species), 1))
    f, j = prog.rhs_jac(y, {'K': k_arr}, np.arange(5))
    assert np.isnan(f[0, 2]) and np.isfinite(f[0, [0, 1, 3, 4]]).all()
    if backend == 'compiled':
        fn, jn = _native_rhs_jac(prog, y, {'K': k_arr})
        assert np.isnan(fn[0, 2]) and np.array_equal(fn[0, [0, 1, 3, 4]], f[0, [0, 1, 3, 4]])
        assert np.array_equal(np.isnan(jn), np.isnan(j))


@pytest.mark.parametrize('backend', BACKENDS)
def test_r5_l2_lazy_guard_exceeds_12_operand_chunking(backend):
    _require_backend(backend)
    names = [f'S{i}' for i in range(15)]
    species = dict.fromkeys(names, {})
    expr = ' + '.join(f'where(log({name} - 1.0) > -100.0, {name}, 0.0)' for name in names)
    dcdt = dict.fromkeys(names, '0')
    dcdt['S0'] = '-' + expr
    prog = reaction_ir.compile_reactions(
        species, {}, {}, {}, dcdt, N=2, non_negative_rates=False, zero_floor=set(names))
    y = np.full((15, 2), 2.0)
    y[13, 1] = 0.5  # log(S13 - 1) = NaN in the second 12-wide _ok chunk.
    f, j = prog.rhs_jac(y, {}, np.arange(2))
    assert np.isfinite(f[:, 0]).all()
    assert np.isfinite(j[0]).all()
    assert np.isnan(f[0, 1])
    assert np.isnan(j[1, 0, 13])
    assert j[1, 0, 0] == -1.0
    if backend == 'compiled':
        fn, jn = _native_rhs_jac(prog, y, {})
        assert np.isfinite(fn[:, 0]).all()
        assert np.isnan(fn[0, 1])
        assert np.isfinite(jn[0]).all()
        assert np.isnan(jn[1, 0, 13])
        assert jn[1, 0, 0] == -1.0


@pytest.mark.parametrize('backend', BACKENDS)
def test_r5_l2_lazy_guard_combined_with_implicit_ph(backend):
    _require_backend(backend)
    b = Batch(tend=0.1, dt=0.05, ode_method='batched_stiff', N=2,
              ph_coupling='implicit', negative_policy='raise')
    b.reaction_backend = backend
    b.add_species('A', [2.0, 2.0])
    b.add_species('Anion', [1e-7, 1e-7])
    b.add_species('pH', [7.0, 7.0])
    b.add_ion('Anion', -1, read_only=True)
    b.rates['R'] = 'where(log(A - 1.0) > -100.0, A, 0.0)'
    b.dcdt.update(A='-R', Anion='0', pH='0')
    _, prog, _ = b._batched_program()
    consts = b._reaction_constants()
    y = np.array([[2.0, 0.5], [1e-7, 1e-7], [7.0, 7.0]])
    f, j = prog.rhs_jac(y, consts, np.arange(2))
    assert np.isfinite(f[:, 0]).all() and np.isfinite(j[0]).all()
    assert np.isnan(f[0, 1]) and np.isnan(j[1, 0, 0])
    if backend == 'compiled':
        fn, jn = _native_rhs_jac(prog, y, consts)
        assert np.isfinite(fn[:, 0]).all() and np.isnan(fn[0, 1])
        assert np.isfinite(jn[0]).all() and np.isnan(jn[1, 0, 0])
