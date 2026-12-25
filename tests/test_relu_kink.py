"""Tests for the one-sided relu tangent at the kink (#155)."""

import re
import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from benchmarks.benchmark_batched_reactions import build_case
from porousmedialab import Batch, Column, reaction_backend, reaction_ir, reaction_lowering, rosenbrock
from tests.fixtures import mls_wc


BACKENDS = ('numpy', 'compiled')


def _require_backend(backend):
    if backend == 'compiled' and not reaction_backend.available():
        pytest.skip('numba not installed')


def _native_rhs_jac(prog, y, constants):
    assert y.shape == (len(prog.ir.dcdt), prog.size)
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


def _eval_rhs_jac(prog, y, constants, backend):
    assert y.shape == (len(prog.ir.dcdt), prog.size)
    if backend == 'compiled':
        return _native_rhs_jac(prog, y, constants)
    return prog.rhs_jac(y, constants, np.arange(prog.size))


def _assert_bitwise(actual, expected):
    assert np.array_equal(actual, expected, equal_nan=True)
    finite = ~np.isnan(actual)
    assert_array_equal(np.signbit(actual[finite]), np.signbit(expected[finite]))


def _s1_batch(ode_method='batched_stiff', backend='numpy', policy='raise', a0=0.0, p0=0.0,
              tend=1.0, dt=0.1):
    kw = dict(rtol=1e-10, atol=1e-14) if ode_method == 'scipy' else dict(
        rtol=1e-6, atol=1e-10, reaction_backend=backend)
    b = Batch(tend=tend, dt=dt, ode_method=ode_method, negative_policy=policy, **kw)
    b.add_species('A', a0)
    b.add_species('P', p0)
    b.constants.update(k=1e10, Kd=0.5, s=1.0)
    b.rates['R'] = 'k * (A - P / Kd)'
    b.dcdt.update(A='-R', P='R + s')
    return b


def _all_raise(model):
    for info in model.species.values():
        if info.get('negative_policy') in (None, 'clip'):
            info['negative_policy'] = 'raise'
    return model


def _compile_model_program(model):
    if not model.streaming and not model.dynamic_functions:
        model.pre_run_methods()
    model._compile_batched()
    return model._batched_program()[1]


def _compile_with_switch(monkeypatch, enabled, fn):
    with monkeypatch.context() as ctx:
        ctx.setattr(reaction_ir, '_RELU_KINK_RULE', enabled)
        return fn()


# T1: S1 issue reproduction, 'raise', A0 = P0 = 0
@pytest.mark.parametrize('backend', BACKENDS)
def test_t1_s1_issue_raise_from_zero(backend):
    _require_backend(backend)
    b = _s1_batch('batched_stiff', backend, 'raise', a0=0.0, p0=0.0)
    b.solve(verbose=False)
    assert_array_equal(b.A.concentration[0], 0.0)
    assert float(b.A.concentration[0, -1]) == 0.0
    assert_allclose(float(b.P.concentration[0, -1]), 1.0, rtol=0.0, atol=1e-12)
    assert b.reaction_solver_stats.node_accepted == 10
    assert b.reaction_solver_stats.node_rejected == 0


# T2: S1 with P produced by R1 = k1 * X
@pytest.mark.parametrize('backend', BACKENDS)
def test_t2_s1_with_reaction_source_for_product(backend):
    _require_backend(backend)
    b = Batch(tend=1.0, dt=0.1, ode_method='batched_stiff', rtol=1e-6, atol=1e-10,
              negative_policy='raise', reaction_backend=backend)
    b.add_species('A', 0.0)
    b.add_species('P', 0.0)
    b.add_species('X', 1.0)
    b.constants.update(k=1e10, Kd=0.5, k1=1.0)
    b.rates['R1'] = 'k1 * X'
    b.rates['R'] = 'k * (A - P / Kd)'
    b.dcdt.update(A='-R', P='R + R1', X='-R1')
    b.solve(verbose=False)
    assert_array_equal(b.A.concentration[0], 0.0)
    assert_allclose(float(b.P.concentration[0, -1]), 1.0 - np.exp(-1.0), rtol=0.0, atol=1e-6)


# T3: Jacobian at the kink matches one-sided FD from above and NumPy/compiled bitwise parity
@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('species,rate,consts,state,expected_row', [
    (('A', 'P'), 'k * (A - P / Kd)', {'k': 1e10, 'Kd': 0.5}, (0.0, 0.0), [1e10, -0.0]),
    (('M', 'B', 'C'), 'k * M * (1 - B * C / K)', {'k': 1e6, 'K': 0.5}, (0.0, 1.0, 1.0), [-0.0, 0.0, 0.0]),
    (('A', 'B', 'C'), 'k * A * log(B / C)', {'k': 2.0}, (0.0, 0.5, 1.0), [-0.0, 0.0, 0.0]),
])
def test_t3_kink_jacobian_matches_one_sided_fd_and_parity(backend, species, rate, consts, state, expected_row):
    _require_backend(backend)
    names = {s: {} for s in (*species, 'X')}
    dcdt = {s: '0' for s in species}
    dcdt['X'] = 'R'
    prog = reaction_ir.compile_reactions(
        names, {}, consts, {'R': rate}, dcdt, N=1, non_negative_rates=True, zero_floor=set(species))
    y = np.array([[v] for v in (*state, 0.0)], dtype=float)
    f_np, j_np = prog.rhs_jac(y, consts, np.arange(1))
    f, j = _eval_rhs_jac(prog, y, consts, backend)
    row = j[0, -1, :-1]

    expected = np.array(expected_row, dtype=float)
    _assert_bitwise(row, expected)
    _assert_bitwise(f, f_np)
    _assert_bitwise(j, j_np)

    r0 = float(f[-1, 0])
    oracle = []
    for idx in range(len(species)):
        h = 1e-7 * max(1.0, abs(state[idx]))
        yp = y.copy()
        yp[idx, 0] += h
        rp = float(prog.rhs(yp, consts, np.arange(1))[-1, 0])
        oracle.append((rp - r0) / h)
    oracle = np.array(oracle)
    assert_allclose(row, oracle, rtol=1e-5, atol=1e-6 * max(1.0, float(np.max(np.abs(oracle)))))


# T4: Unchanged shapes produce bitwise-identical J with switch on vs off. A rate with a sum or a where() always uses it.
@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('species,functions,consts,rates,dcdt,state,same_program', [
    (('A', 'B'), {}, {'k': 5.0}, {'R': 'k * A * B'}, {'A': '-R', 'B': '-R'}, (0.0, 1.0), True),
    (('A', 'B'), {}, {'k': 2.0}, {'R': 'k * A**2 * B'}, {'A': '-R', 'B': '-R'}, (0.0, 1.0), True),
    (('A', 'B'), {}, {'k': 5.0, 'K': 0.1}, {'R': 'k * A / (K + A) * B'},
     {'A': '-R', 'B': '-R'}, (0.0, 1.0), True),
    (('M', 'B'), {}, {'k': 3.0, 'K': 0.5},
     {'R': 'k * M * where(1 - B / K > 0, 1 - B / K, 0)'}, {'M': '-R', 'B': 'R'}, (0.0, 1.0), False),
    (('A',), {}, {'k': 2.0, 'C': 0.5},
     {'R': 'k * where(A > C, A - C, 0) + k * where(C < A, A - C, 0)'
           ' + k * where(C > A, C - A, 0) + k * where(1 - A > 0, 1 - A, 0)'},
     {'A': '-R'}, (0.0,), False),
    (('A', 'C'), {'Om': 'A / K'}, {'k': 1e5, 'K': 0.1},
     {'R1': 'k * A * C', 'R2': 'k * A / (K + A) * C + 0.0 * abs(log(Om)) + 0.0 * R1 / (1 + R1)'},
     {'A': '-R2', 'C': '-R2'}, (0.0, 1.0), False),
])
def test_t4_proven_shapes_match_switch_off_bitwise(monkeypatch, backend, species, functions, consts,
                                                   rates, dcdt, state, same_program):
    _require_backend(backend)
    names = {s: {} for s in species}

    def compile_prog():
        return reaction_ir.compile_reactions(
            names, functions, consts, rates, dcdt, N=1, non_negative_rates=True, zero_floor=set(species))

    prog_on = _compile_with_switch(monkeypatch, True, compile_prog)
    prog_off = _compile_with_switch(monkeypatch, False, compile_prog)
    if same_program:
        assert prog_on.ir.nodes == prog_off.ir.nodes and prog_on.source == prog_off.source
    y = np.array([[v] for v in state], dtype=float)
    f_on, j_on = _eval_rhs_jac(prog_on, y, consts, backend)
    f_off, j_off = _eval_rhs_jac(prog_off, y, consts, backend)
    _assert_bitwise(f_on, f_off)
    _assert_bitwise(j_on, j_off)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('rate,consts', [
    ('k * where(A >= P, A - P, 0)', {'k': 1e10, 's': 1.0}),
    ('k * where(A > P / Kd, A - P / Kd, 0)', {'k': 1e10, 'Kd': 2.0, 's': 1.0}),
    ('k * where(A - P / Kd > 0, A - P / Kd, 0)', {'k': 1e10, 'Kd': 2.0, 's': 1.0}),
    ('where(k * (A - P / Kd) > 0, k * (A - P / Kd), 0)', {'k': 1e10, 'Kd': 2.0, 's': 1.0}),
])
def test_t4_unsafe_where_clamps_prevent_reverse_flux(backend, rate, consts):
    _require_backend(backend)
    b = Batch(tend=1.0, dt=0.1, ode_method='batched_stiff', rtol=1e-6, atol=1e-10,
              negative_policy='raise', reaction_backend=backend)
    b.add_species('A', 0.0)
    b.add_species('P', 0.0)
    b.constants.update(consts)
    b.rates['R'] = rate
    b.dcdt.update(A='-R', P='R + s')
    b.solve(verbose=False)
    assert_array_equal(b.A.concentration[0], 0.0)
    assert float(b.A.concentration[0, -1]) == 0.0
    assert_allclose(float(b.P.concentration[0, -1]), 1.0, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('rate', [
    'where(C >= A, C - A, 0)',
    'where(A <= C, C - A, 0)',
])
def test_t4_non_strict_constant_clamp_gets_kink_rule(monkeypatch, backend, rate):
    _require_backend(backend)
    consts = {'C': 0.5}

    def compile_prog():
        return reaction_ir.compile_reactions(
            {'A': {}, 'X': {}}, {}, consts, {'R': rate}, {'A': '0', 'X': 'R'},
            N=1, non_negative_rates=True, zero_floor={'A'},
        )

    prog_on = _compile_with_switch(monkeypatch, True, compile_prog)
    prog_off = _compile_with_switch(monkeypatch, False, compile_prog)
    assert prog_on.ir.nodes != prog_off.ir.nodes
    y = np.array([[0.0], [0.0]])
    f_np, j_np = prog_on.rhs_jac(y, consts, np.arange(1))
    f_on, j_on = _eval_rhs_jac(prog_on, y, consts, backend)
    _assert_bitwise(f_on, f_np)
    _assert_bitwise(j_on, j_np)
    assert float(j_on[0, 1, 0]) == -1.0


@pytest.mark.parametrize('backend', BACKENDS)
def test_t4_unary_neg_literal_gets_kink_rule(monkeypatch, backend):
    _require_backend(backend)

    def compile_prog():
        return reaction_ir.compile_reactions(
            {'A': {}, 'P': {}, 'X': {}}, {}, {},
            {'R': 'A + (-2) * P'}, {'A': '0', 'P': '0', 'X': 'R'},
            N=1, non_negative_rates=True, zero_floor={'A', 'P'},
        )

    prog_on = _compile_with_switch(monkeypatch, True, compile_prog)
    prog_off = _compile_with_switch(monkeypatch, False, compile_prog)
    assert prog_on.ir.nodes != prog_off.ir.nodes
    y = np.array([[0.0], [0.0], [0.0]])
    f_np, j_np = prog_on.rhs_jac(y, {}, np.arange(1))
    f_on, j_on = _eval_rhs_jac(prog_on, y, {}, backend)
    _assert_bitwise(f_on, f_np)
    _assert_bitwise(j_on, j_np)
    assert float(j_on[0, 2, 0]) == 1.0
    assert float(j_on[0, 2, 1]) == 0.0
    _, j_off = _eval_rhs_jac(prog_off, y, {}, backend)
    assert float(j_off[0, 2, 1]) == -2.0

    b = Batch(tend=1.0, dt=0.1, ode_method='batched_stiff', rtol=1e-6, atol=1e-10,
              negative_policy='raise', reaction_backend=backend)
    b.add_species('A', 0.0)
    b.add_species('P', 0.0)
    b.constants.update(s=1.0)
    b.rates['R'] = 'A + (-2) * P'
    b.dcdt.update(A='-R', P='R + s')
    b.solve(verbose=False)
    assert_array_equal(b.A.concentration[0], 0.0)
    assert_allclose(float(b.P.concentration[0, -1]), 1.0, rtol=0.0, atol=1e-12)


@pytest.mark.parametrize('backend', BACKENDS)
def test_t4_bool_tangent_on_unproven_arg_skips_kink_rule(monkeypatch, backend):
    _require_backend(backend)

    # R = (B > 1) * A - C has an unproven argument whose A-tangent is boolean (B > 1).
    # With only A zero-floored, _is_bool(d) skips emitting a kink node so IR/source match switch-off.
    def compile_a_only():
        return reaction_ir.compile_reactions(
            {'A': {}, 'B': {}, 'C': {}, 'X': {}}, {}, {},
            {'R': '(B > 1) * A - C'}, {'A': '0', 'B': '0', 'C': '0', 'X': 'R'},
            N=1, non_negative_rates=True, zero_floor={'A'},
        )

    prog_on = _compile_with_switch(monkeypatch, True, compile_a_only)
    prog_off = _compile_with_switch(monkeypatch, False, compile_a_only)
    assert prog_on.ir.nodes == prog_off.ir.nodes
    assert prog_on.source == prog_off.source

    prog_all = reaction_ir.compile_reactions(
        {'A': {}, 'B': {}, 'C': {}, 'X': {}}, {}, {},
        {'R': '(B > 1) * A - C'}, {'A': '0', 'B': '0', 'C': '0', 'X': 'R'},
        N=2, non_negative_rates=True, zero_floor={'A', 'B', 'C'},
    )
    y = np.array([[0.0, 0.0], [2.0, 0.5], [0.0, 0.0], [0.0, 0.0]])
    f_np, j_np = prog_all.rhs_jac(y, {}, np.arange(2))
    f, j = _eval_rhs_jac(prog_all, y, {}, backend)
    _assert_bitwise(f, f_np)
    _assert_bitwise(j, j_np)
    _assert_bitwise(j[0, 3, :3], np.array([1.0, 0.0, -0.0]))
    _assert_bitwise(j[1, 3, :3], np.array([0.0, 0.0, -0.0]))


@pytest.mark.parametrize('backend', BACKENDS)
def test_t4_where_sign_changing_no_branch_gets_kink_rule(monkeypatch, backend):
    _require_backend(backend)

    def compile_prog():
        return reaction_ir.compile_reactions(
            {'A': {}, 'B': {}, 'P': {}, 'X': {}}, {}, {},
            {'R': 'where(B > 1, A, -P)'}, {'A': '0', 'B': '0', 'P': '0', 'X': 'R'},
            N=1, non_negative_rates=True, zero_floor={'A', 'B', 'P'},
        )

    prog_on = _compile_with_switch(monkeypatch, True, compile_prog)
    prog_off = _compile_with_switch(monkeypatch, False, compile_prog)
    assert prog_on.ir.nodes != prog_off.ir.nodes

    y = np.array([[0.0], [0.0], [0.0], [0.0]])
    f_np, j_np = prog_on.rhs_jac(y, {}, np.arange(1))
    f_on, j_on = _eval_rhs_jac(prog_on, y, {}, backend)
    _assert_bitwise(f_on, f_np)
    _assert_bitwise(j_on, j_np)
    _assert_bitwise(j_on[0, 3, :3], np.array([0.0, 0.0, -0.0]))
    _, j_off = _eval_rhs_jac(prog_off, y, {}, backend)
    assert float(j_off[0, 3, 2]) == -1.0


# T5: The rule does not change the values of a water column and of all-'raise' vansjo
def test_t5_rule_keeps_the_values_of_two_models(monkeypatch):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        mls_model = mls_wc.build()
        next(mls_wc.replay(mls_model, days=1))
        vansjo_model = _all_raise(build_case('vansjo', 1, 'batched_stiff'))

    for model in (mls_model, vansjo_model):
        prog_on = _compile_with_switch(monkeypatch, True, lambda m=model: _compile_model_program(m))
        prog_off = _compile_with_switch(monkeypatch, False, lambda m=model: _compile_model_program(m))
        assert prog_on is not prog_off
        state = np.array([species['concentration'][:, 0] for species in model.species.values()])
        assert (state == 0).any()
        constants = model._reaction_constants()
        for on, off in zip(prog_on.rhs_jac(state, constants, np.arange(model.N)),
                           prog_off.rhs_jac(state, constants, np.arange(model.N))):
            _assert_bitwise(on, off)


# T6: NumPy lazy kink path on sediment all-'raise' + shared kink tangent + _relu_gate_plan 3-tuple
@pytest.mark.parametrize('backend', BACKENDS)
def test_t6_numpy_lazy_path_sediment_all_raise(monkeypatch, backend):
    _require_backend(backend)
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = _all_raise(build_case('sediment', 1, 'batched_stiff'))

    prog_on = _compile_with_switch(monkeypatch, True, lambda: _compile_model_program(model))
    prog_off = _compile_with_switch(monkeypatch, False, lambda: _compile_model_program(model))
    assert prog_on is not prog_off

    lazy_kink_lines = re.findall(
        r'^\s*v\d+ = np\.where\(v\d+, v\d+, v\d+ \* \(v\d+ > 0\)\) if a\d+(?: or a\d+)* else v\d+$',
        prog_on.source,
        flags=re.MULTILINE,
    )
    assert len(lazy_kink_lines) == 15

    # Every eager relu line in rhs_jac must be identical to the switch-off program (no eager tangent relu).
    def eager_relus(source):
        rhs_jac_block = source.split('def rhs_jac(Y, K):', 1)[1].split('def rates(Y, K):', 1)[0]
        return [
            line for line in rhs_jac_block.splitlines()
            if ' * (' in line and ' > 0)' in line and ' if a' not in line
        ]

    assert len(eager_relus(prog_on.source)) == len(eager_relus(prog_off.source))

    # At a state without exact zeros, f and J match the switch-off program bitwise.
    constants = model._expression_constants()
    y = np.vstack([
        np.maximum(np.asarray(info['concentration'][:, 0], dtype=float), 1e-6)
        for info in model.species.values()
    ])
    f_on, j_on = _eval_rhs_jac(prog_on, y, constants, backend)
    f_off, j_off = _eval_rhs_jac(prog_off, y, constants, backend)
    _assert_bitwise(f_on, f_off)
    _assert_bitwise(j_on, j_off)

    # _relu_gate_plan preserves its 3-tuple return signature.
    roots = (*prog_on.ir.dcdt, *prog_on.ir.jac.values())
    reachable = reaction_ir._reachable(prog_on.ir.nodes, roots)
    zero_eq, gate_map, skip = reaction_ir._relu_gate_plan(prog_on.ir.nodes, reachable, roots)
    assert isinstance(zero_eq, set) and isinstance(gate_map, dict) and isinstance(skip, set)


def test_t6_shared_kink_tangent_merges_zero_flags():
    # Two zero-floored species sharing one kink tangent node:
    # 1) When a second zero flag is defined after the kink node, NumPy emits it eagerly.
    prog_eager = reaction_ir.compile_reactions(
        {'A': {}, 'B': {}, 'C': {}}, {}, {'k': 2.0},
        {'R': 'k * (C - A - B)'}, {'A': '-R', 'B': '-R', 'C': '0'},
        N=3, non_negative_rates=True, zero_floor={'A', 'B', 'C'},
    )
    assert not re.search(r'if a\d+ or a\d+ else v\d+', prog_eager.source)

    # 2) When both zero flags exist before the kink node, NumPy emits it lazily with 'or'.
    prog_lazy = reaction_ir.compile_reactions(
        {'A': {}, 'B': {}, 'C': {}}, {}, {'k': 2.0},
        {'R0': 'k * A * B', 'R': 'k * (C - A - B)'}, {'A': '-R0 - R', 'B': '-R0 - R', 'C': '0'},
        N=3, non_negative_rates=True, zero_floor={'A', 'B', 'C'},
    )
    assert re.search(r'if a\d+ or a\d+ else v\d+', prog_lazy.source)

    y = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0], [1.0, 1.0, 0.0]])
    for prog in (prog_eager, prog_lazy):
        _, j = prog.rhs_jac(y, {'k': 2.0}, np.arange(3))
        assert j[2, 0, 0] == 0.0 and j[2, 0, 1] == 0.0
        if prog is prog_eager:
            assert j[0, 0, 0] == 0.0 and j[0, 0, 1] == 0.0
            assert j[1, 0, 0] == 0.0 and j[1, 0, 1] == 0.0

    # Single-flag-active runtime batches verify 'or' (not 'and') when only one zero flag is live:
    # Batch A: only A == 0 is active (all B > 0); Batch B: only B == 0 is active (all A > 0).
    y_a_only = np.array([[0.0, 1.0], [1.0, 1.0], [1.0, 3.0]])
    _, j_a = prog_lazy.rhs_jac(y_a_only, {'k': 2.0}, np.arange(2))
    assert float(j_a[0, 0, 0]) == -2.0 and float(j_a[0, 1, 0]) == -2.0
    assert float(j_a[1, 0, 0]) == 0.0

    y_b_only = np.array([[1.0, 1.0], [0.0, 1.0], [1.0, 3.0]])
    _, j_b = prog_lazy.rhs_jac(y_b_only, {'k': 2.0}, np.arange(2))
    assert float(j_b[0, 1, 1]) == -2.0 and float(j_b[0, 0, 1]) == -2.0
    assert float(j_b[1, 1, 1]) == 0.0


# T7: S2 mineral precipitation/dissolution pair
@pytest.mark.parametrize('backend', BACKENDS)
def test_t7_s2_mineral_pair_matches_lsoda_without_extra_attempts(monkeypatch, backend):
    _require_backend(backend)

    def make_s2(ode_method):
        kw = dict(rtol=1e-10, atol=1e-14) if ode_method == 'scipy' else dict(
            rtol=1e-6, atol=1e-10, reaction_backend=backend)
        b = Batch(tend=2.0, dt=0.1, ode_method=ode_method, negative_policy='raise', **kw)
        b.add_species('Mn', 1.0)
        b.add_species('C', 1.0)
        b.add_species('M', 0.0)
        b.constants.update(k1=1.0, k2=1e6, K=0.5)
        b.rates['Rp'] = 'k1 * (Mn * C / K - 1)'
        b.rates['Rd'] = 'k2 * M * (1 - Mn * C / K)'
        b.dcdt.update(Mn='-Rp + Rd', C='-Rp + Rd', M='Rp - Rd')
        return b

    ref = make_s2('scipy')
    ref.solve(verbose=False)
    m_ref = float(ref.M.concentration[0, -1])

    b_on = make_s2('batched_stiff')
    b_on.solve(verbose=False)
    assert_allclose(float(b_on.M.concentration[0, -1]), m_ref, rtol=0.0, atol=1e-6)
    assert b_on.reaction_solver_stats.node_attempts <= 171

    with monkeypatch.context() as ctx:
        ctx.setattr(reaction_ir, '_RELU_KINK_RULE', False)
        b_off = make_s2('batched_stiff')
        b_off.solve(verbose=False)
    assert b_on.reaction_solver_stats.node_attempts <= b_off.reaction_solver_stats.node_attempts


# T9: Multi-species reversible k * (A * B - C / Kd)
@pytest.mark.parametrize('backend', BACKENDS)
def test_t9_multispecies_reversible_kink_and_batch(backend):
    _require_backend(backend)
    consts = {'k': 1e10, 'Kd': 0.5}
    prog = reaction_ir.compile_reactions(
        {'A': {}, 'B': {}, 'C': {}, 'X': {}}, {}, consts,
        {'R': 'k * (A * B - C / Kd)'}, {'A': '0', 'B': '0', 'C': '0', 'X': 'R'},
        N=1, non_negative_rates=True, zero_floor={'A', 'B', 'C'},
    )
    y = np.array([[0.0], [1.0], [0.0], [0.0]])
    f_np, j_np = prog.rhs_jac(y, consts, np.arange(1))
    f, j = _eval_rhs_jac(prog, y, consts, backend)
    _assert_bitwise(j[0, 3, :3], np.array([1e10, 0.0, -0.0]))
    _assert_bitwise(f, f_np)
    _assert_bitwise(j, j_np)

    b = Batch(tend=1.0, dt=0.1, ode_method='batched_stiff', rtol=1e-6, atol=1e-10,
              negative_policy='raise', reaction_backend=backend)
    b.add_species('A', 0.0)
    b.add_species('B', 1.0)
    b.add_species('C', 0.0)
    b.constants.update(k=1e10, Kd=0.5, s=1.0)
    b.rates['R'] = 'k * (A * B - C / Kd)'
    b.dcdt.update(A='-R', B='-R', C='R + s')
    b.solve(verbose=False)
    assert_array_equal(b.A.concentration[0], 0.0)
    assert_allclose(b.B.concentration[0], 1.0, rtol=0.0, atol=1e-12)
    assert_allclose(float(b.C.concentration[0, -1]), 1.0, rtol=0.0, atol=1e-12)


# T10: Implicit pH dissolution with CO3 bound by ph_alpha
@pytest.mark.parametrize('backend', BACKENDS)
def test_t10_implicit_ph_dissolution_at_depleted_mineral(monkeypatch, backend):
    _require_backend(backend)

    def build_model():
        b = Batch(tend=0.1, dt=0.05, ode_method='batched_stiff', ph_coupling='implicit',
                  negative_policy='raise', reaction_backend=backend)
        b.add_species('DIC', 1.0)
        b.add_species('Ca', 1.0)
        b.add_species('M', 0.0)
        b.add_species('Bg', 1.5, negative_policy='allow')
        b.add_species('pH', 8.0, negative_policy='raise')
        b.add_acid(('CO2', 'HCO3', 'CO3'), (6.2, 10.1), total='DIC')
        b.add_background_charge('Bg')
        b.constants.update(k=1e6, K=1e-6, k_ph=0.5)
        b.rates['Rd'] = 'k * M * (1 - Ca * CO3 / K)'
        b.rates['Rph'] = 'k_ph * CO3'
        b.dcdt.update(DIC='Rd - Rph', Ca='Rd', M='-Rd', Bg='0', pH='0')
        return b

    model_on = build_model()
    prog_on = _compile_with_switch(monkeypatch, True, lambda: _compile_model_program(model_on))
    model_off = build_model()
    prog_off = _compile_with_switch(monkeypatch, False, lambda: _compile_model_program(model_off))

    consts = model_on._reaction_constants()
    # M = 0, supersaturated (Ca * CO3 / K > 1); match compiled species order (includes TIME).
    names = list(model_on.species)
    y = np.array([[info['concentration'][0, 0]] for info in model_on.species.values()], dtype=float)
    f_np, j_np = prog_on.rhs_jac(y, consts, np.arange(prog_on.size))
    f_on, j_on = _eval_rhs_jac(prog_on, y, consts, backend)
    f_off, j_off = _eval_rhs_jac(prog_off, y, consts, backend)
    _assert_bitwise(f_on, f_np)
    _assert_bitwise(j_on, j_np)
    _assert_bitwise(f_on, f_off)
    m_col = names.index('M')
    # Dissolution Rd at M = 0, Omega > 1 must give zero tangent in the M column.
    assert_array_equal(j_on[0, :, m_col], 0.0)
    assert float(j_off[0, m_col, m_col]) > 0.0
    # Non-M columns (including implicit pH feedback from Rph) equal the switch-off program.
    for col in range(len(names)):
        if col != m_col:
            _assert_bitwise(j_on[0, :, col], j_off[0, :, col])


# T11: Column smoke with S1 reactions (N = 5, 'raise', batched_stiff)
@pytest.mark.parametrize('backend', BACKENDS)
def test_t11_column_smoke_s1_reactions(backend):
    _require_backend(backend)
    col = Column(length=1.0, dx=0.25, tend=0.5, dt=0.1, ode_method='batched_stiff',
                 rtol=1e-6, atol=1e-10, negative_policy='raise', reaction_backend=backend)
    assert col.N == 5
    for name in ('A', 'P'):
        col.add_species(theta=0.5, name=name, D=1e-6, init_conc=0.0,
                        bc_top_value=0.0, bc_top_type='flux',
                        bc_bot_value=0.0, bc_bot_type='flux')
    col.constants.update(k=1e10, Kd=0.5, s=1.0)
    col.rates['R'] = 'k * (A - P / Kd)'
    col.dcdt.update(A='-R', P='R + s')
    col.solve(verbose=False)
    assert_array_equal(col.A.concentration, 0.0)
    assert_allclose(col.P.concentration[:, -1], 0.5, rtol=0.0, atol=1e-11)


# T12: 'allow' operand disables proof for 'raise' direction; 'allow' column unchanged
@pytest.mark.parametrize('backend', BACKENDS)
def test_t12_allow_operand_disables_proof_and_keeps_allow_column(monkeypatch, backend):
    _require_backend(backend)

    # First: exact spec expression k * (A - Q), plus multiplicative k * A * Q where
    # only Q being 'allow' prevents the proof from succeeding.
    for expr, state, expected_dA in (
        ('k * (A - Q)', (0.0, 0.0), 10.0),
        ('k * A * Q', (0.0, -1.0), -0.0),
    ):
        consts = {'k': 10.0}

        def compile_prog(rate=expr):
            return reaction_ir.compile_reactions(
                {'A': {}, 'Q': {}, 'X': {}}, {}, consts,
                {'R': rate}, {'A': '0', 'Q': '0', 'X': 'R'},
                N=1, non_negative_rates=True, allow_negative={'Q'}, zero_floor={'A'},
            )

        prog_on = _compile_with_switch(monkeypatch, True, compile_prog)
        prog_off = _compile_with_switch(monkeypatch, False, compile_prog)
        assert prog_on.ir.nodes != prog_off.ir.nodes

        y = np.array([[state[0]], [state[1]], [0.0]])
        _, j_on = _eval_rhs_jac(prog_on, y, consts, backend)
        _, j_off = _eval_rhs_jac(prog_off, y, consts, backend)
        _assert_bitwise(j_on[0, 2, 0:1], np.array([expected_dA]))
        # Q column is unchanged.
        _assert_bitwise(j_on[0, :, 1], j_off[0, :, 1])


# T13: Special tangents at the kink: NaN, -0.0, +inf, -inf
@pytest.mark.parametrize('backend', BACKENDS)
@pytest.mark.parametrize('name,rate,consts,state,exp_on,exp_off,singular', [
    ('neg_zero', '-A * B', {}, (0.0, 0.0, 0.0), -0.0, -0.0, False),
    ('pos_inf', 'k * (A / B) - C', {'k': 1e300}, (0.0, 1e-15, 0.0), np.inf, np.inf, True),
    ('neg_inf', 'C - k * (A / B)', {'k': 1e300}, (0.0, 1e-15, 0.0), np.nan, -np.inf, True),
    ('nan', '(k * A) * k - (k * A) * k', {'k': 1e200}, (0.0, 1.0, 0.0), np.nan, np.nan, True),
])
def test_t13_special_tangents_at_kink(monkeypatch, backend, name, rate, consts, state,
                                      exp_on, exp_off, singular):
    _require_backend(backend)

    def build_model():
        b = Batch(tend=0.1, dt=0.1, ode_method='batched_stiff', rtol=1e-6, atol=1e-10,
                  negative_policy='raise', reaction_backend=backend)
        for s_name, init in zip(('A', 'B', 'C'), state):
            b.add_species(s_name, init)
        b.constants.update(consts)
        b.rates['R'] = rate
        b.dcdt.update(A='0', B='0', C='R')
        return b

    model_on = build_model()
    prog_on = _compile_with_switch(monkeypatch, True, lambda: _compile_model_program(model_on))
    model_off = build_model()
    prog_off = _compile_with_switch(monkeypatch, False, lambda: _compile_model_program(model_off))
    names = list(model_on.species)
    y = np.array([[info['concentration'][0, 0]] for info in model_on.species.values()], dtype=float)
    _, j_on = _eval_rhs_jac(prog_on, y, model_on._expression_constants(), backend)
    _, j_off = _eval_rhs_jac(prog_off, y, model_off._expression_constants(), backend)

    row_c, col_a = names.index('C'), names.index('A')
    val_on, val_off = j_on[0, row_c, col_a], j_off[0, row_c, col_a]
    _assert_bitwise(np.array([val_on]), np.array([exp_on]))
    _assert_bitwise(np.array([val_off]), np.array([exp_off]))
    if name in ('neg_zero', 'pos_inf', 'nan'):
        _assert_bitwise(np.array([val_on]), np.array([val_off]))

    for model, prog in ((model_on, prog_on), (model_off, prog_off)):
        if singular:
            with pytest.raises(rosenbrock.SingularTangent):
                _integrate_once(model, prog, y, backend)
        else:
            out, _ = _integrate_once(model, prog, y, backend)
            assert np.isfinite(out).all()


def test_t13_non_negative_rates_false_unchanged(monkeypatch):
    def compile_prog():
        return reaction_ir.compile_reactions(
            {'A': {}, 'P': {}}, {}, {'k': 1e10, 'Kd': 0.5},
            {'R': 'k * (A - P / Kd)'}, {'A': '-R', 'P': 'R'},
            N=1, non_negative_rates=False, zero_floor={'A', 'P'},
        )

    prog_on = _compile_with_switch(monkeypatch, True, compile_prog)
    prog_off = _compile_with_switch(monkeypatch, False, compile_prog)
    assert prog_on.ir.nodes == prog_off.ir.nodes
    assert prog_on.source == prog_off.source


def _integrate_once(model, prog, y, backend):
    consts = model._expression_constants()
    if backend == 'compiled':
        return reaction_backend.integrate(model, prog, y.copy(), consts, rosenbrock._Work())
    return rosenbrock.integrate(
        prog, y.copy(), model.dt, consts,
        rtol=model.rtol, atol=model.atol, max_attempts=model.ode_max_substeps)


# T14: Default 'clip' models (sediment and vansjo) have unchanged program source
@pytest.mark.parametrize('name', ('sediment', 'vansjo'))
def test_t14_clip_models_program_source_unchanged(monkeypatch, name):
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        model = build_case(name, 1, 'batched_stiff')
    prog_on = _compile_with_switch(monkeypatch, True, lambda: _compile_model_program(model))
    prog_off = _compile_with_switch(monkeypatch, False, lambda: _compile_model_program(model))
    assert prog_on is not prog_off
    assert prog_on.ir.nodes == prog_off.ir.nodes
    assert prog_on.source == prog_off.source


# T15: Route (ii) S3b crossing control
@pytest.mark.parametrize('backend', BACKENDS)
def test_t15_route_ii_sub_atol_kink_crossing(backend):
    _require_backend(backend)
    b = _s1_batch('batched_stiff', backend, 'clip', a0=1e-12, p0=1e-14)
    b.solve(verbose=False)
    assert float(b.A.concentration[0, -1]) <= 1e-10
