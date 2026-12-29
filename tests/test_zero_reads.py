"""A species that is used up is read as 0 (stored as 1e-75), so a rate stops with it.

A 'clip' species in a logarithm, a root or another singular position keeps the read of 1e-16.
"""

import itertools
import warnings

import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from benchmarks.benchmark_batched_reactions import build_case
from porousmedialab import (
    Batch, Column, Fixed, Flux, Reservoir, _argument_floor, desolver, reaction_backend, reaction_ir)

pytestmark = pytest.mark.filterwarnings('ignore::porousmedialab.UnusedNameWarning')
AUTO = 'k * (Me * S / Ksp - 1)'
WRITTEN = 'where(Me * S / Ksp > 1, k * (Me * S / Ksp - 1), 0)'
SOLVERS = [('batched_stiff', 'numpy'), ('batched_stiff', 'compiled'), ('scipy', 'LSODA'),
           ('scipy', 'BDF'), ('scipy', 'Radau'), ('scipy_sequential', None)]
BACKENDS = SOLVERS[:2]
METHODS = [SOLVERS[0], SOLVERS[2], SOLVERS[5]]


@pytest.fixture(autouse=True)
def _stop_a_stalled_solver(monkeypatch):
    """Fail a case that stalls. LSODA has no limit of its own and would block the suite."""
    solve = desolver.solve_ivp

    def limited(rhs, *args, **kwargs):
        calls = itertools.count()

        def counted(t, y):
            assert next(calls) < 100_000, 'the solver stalls'
            return rhs(t, y)

        return solve(counted, *args, **kwargs)

    monkeypatch.setattr(desolver, 'solve_ivp', limited)


def _options(solver):
    method, detail = solver
    if detail == 'compiled' and not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    key = {'batched_stiff': 'reaction_backend', 'scipy': 'scipy_method'}.get(method)
    return {'ode_method': method, **({key: detail} if detail else {})}


def _batch(solver, start, rate, dcdt, constants, tend=1.0, functions=(), policy='clip', **options):
    model = Batch(tend, 0.1, negative_policy=policy, **_options(solver), **options)
    for name, value in start.items():
        model.add_species(name, value)
    model.constants.update(constants)
    model.functions.update(functions)
    model.rates['R'] = rate
    model.dcdt.update(dcdt)
    return model


def _end(model):
    model.solve(verbose=False)
    return {name: float(species.concentration[0, -1]) for name, species in model.species.items()}


def _mineral(solver, rate=AUTO, me=0.01, dme='-R', mineral=0.0, ksp=1e-20, **options):
    start, constants = {'Me': me, 'S': 1.0, 'MeS': mineral}, {'k': 0.1, 'Ksp': ksp, 'n': 0.5}
    return _batch(solver, start, rate, {'Me': dme, 'S': '-R', 'MeS': 'R'}, constants, **options)


def _rates(rate, a=0.0, functions=(), names='AB', **options):
    """Return the rate of a one-node program at A = a and with every other species absent."""
    zero = options.pop('zero', set(names))
    program = reaction_ir.compile_reactions(
        {name: {} for name in names}, dict(functions), {'K': 0.0, 'n': 0.5}, {'R': rate}, dict.fromkeys(names, '0'),
        N=1, non_negative_rates=False, zero_floor=zero, **options)
    state = np.zeros((len(names), 1))
    state[0] = a
    return float(np.ravel(program.rates(state, {'K': 0.0, 'n': 0.5}, np.arange(1)))[0])


# 1. The defect. 0.01 of the metal gives 0.01 of the mineral. 4.34.1 gives 0.9999.
@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('rate', (AUTO, WRITTEN), ids=('automatic', 'written'))
def test_mineral_stops_when_the_metal_is_gone(solver, rate):
    end = _end(_mineral(solver, rate, tend=10.0))
    assert_allclose([end['MeS'], end['S']], [0.01, 0.99], rtol=0, atol=1e-6)
    assert end['Me'] <= 2e-12


@pytest.mark.parametrize('solver', SOLVERS)
def test_absent_metal_forms_no_mineral(solver):
    assert _end(_mineral(solver, me=0.0)) == {'Me': 0.0, 'S': 1.0, 'MeS': 0.0}


# The comparison and its branch agree. 4.34.1 dissolves 0.1 of the mineral for 'raise'.
@pytest.mark.parametrize('solver', METHODS)
@pytest.mark.parametrize('policy', ('clip', 'raise'))
def test_written_clamp_never_runs_backwards(solver, policy):
    assert _end(_mineral(solver, WRITTEN, me=0.0, dme='0', mineral=0.2, policy=policy))['MeS'] == 0.2


@pytest.mark.parametrize('solver', BACKENDS)
@pytest.mark.parametrize('coupling, me', (('operator_split', 0.01), ('operator_split', 0.0), ('monolithic', 0.0)))
def test_column(solver, coupling, me):
    column = Column(1.0, 0.5, 1.0, 0.05, coupling=coupling, streaming=True, **_options(solver))
    for name, value in (('Me', me), ('S', 1.0)):
        column.add_species(1.0, name, 5.0, value, 0.0, 'neumann', 0.0, 'neumann')
    column.add_species(theta=1.0, name='MeS', init_conc=0.2, mobile=False)
    column.constants.update(k=0.1, Ksp=1e-20)
    column.rates['R'] = AUTO
    column.dcdt.update(Me='-R', S='-R', MeS='R')
    for _ in range(20):
        column.step(0.05)
    assert_allclose(column.profiles['MeS'] - 0.2, me, rtol=0, atol=1e-6)


# A state saved by 4.34.1 holds 1e-16 of the metal. Without the BDF repeat LSODA fails or stalls on it.
@pytest.mark.parametrize('solver, functions', (*((solver, {}) for solver in METHODS),
                                               (METHODS[0], {'f': 'S % 2'})))
def test_restart_from_a_stored_trace(solver, functions):
    model = _mineral(solver, me=1e-16, functions=functions)
    end = _end(model)
    assert_allclose([end['MeS'], end['S']], [0.0, 1.0], rtol=0, atol=1e-6)
    if solver[0] == 'batched_stiff':
        assert (model.reaction_solver_stats.last_route == 'ros3') == (not functions)


# A species that starts at 0 has no slope there, as on 4.34.1. With a slope the solver takes the uptake for linear and
# misses that the supply is stronger. K is as small as atol.
@pytest.mark.parametrize('solver', BACKENDS)
@pytest.mark.parametrize('rate, expected', [('A / (K + A)', 0.0100693), ('1 - exp(-A / K)', 0.0100024)])
@pytest.mark.parametrize('clamped', (True, False))
def test_supply_passes_a_saturated_uptake(solver, rate, expected, clamped):
    model = _batch(solver, {'A': 0.0}, rate, {'A': 'supply - R'}, {'K': 1e-6, 'supply': 1.1}, tend=0.1,
                   non_negative_rates=clamped)
    assert_allclose(_end(model)['A'], expected, rtol=1e-3)


# Two pools share one demand, both run out, and one has a weak supply. Every solver finishes, as on 4.34.1.
@pytest.mark.parametrize('solver', METHODS)
@pytest.mark.parametrize('guard', ('', ' + 1e-20', ' + np.power(10.0, -20)', ' + np.finfo(np.float64).tiny'))
def test_pools_that_share_a_demand_run_out(solver, guard):
    model = _batch(solver, {'A': 0.05, 'B': 0.1}, f'A / (A + B{guard})', {'A': 'supply - R', 'B': '-Q'},
                   {'supply': 0.05}, tend=0.3)
    model.rates['Q'] = f'B / (A + B{guard})'
    end = _end(model)
    assert end['A'] + end['B'] <= 4e-6


# A supplied species under a clamped rate with fixed negative factors. The rate is 0, so all of A stays.
# 4.34.1 turns A into P with 'raise'.
SIGNED = {'m': -1.0, 'Om': 2.0, 'T': 4.0, 'Tmin': 5.0, 'Ks': 0.1, 'n': 2.0}


@pytest.mark.parametrize('solver', BACKENDS)
@pytest.mark.parametrize('policy', ('clip', 'raise'))
@pytest.mark.parametrize('rate, product', [
    ('k * A * m', 0.0), ('k * (1 - Om) * A', 0.0), ('k * (T - Tmin) * A / (Ks + A)', 0.0), ('+(k * (1 - Om) * A)', 0.0),
    ('k * (1 - Om) * A + k * (1 - Om) * A * B', 0.0), ('where(B > 0.5, k * (1 - Om) * A, 0)', 0.0),
    ('k * (A / T - 1)', 0.0), ('k * A * (m + (1 - Om) * B)', 0.0), ('k * A * where(B > 0.5, 1 - Om, 0)', 0.0),
    ('k * A * m**3', 0.0), ('k * A * (B + 2 * m)**3', 0.0), ('m * k * (1 - Om) * A', 1.0),
    ('k * (1 - Om) * (T - Tmin) * A / (Ks + A)', 1.0), ('k * A * (m * B)**2', 1.0), ('k * A * (m * B)**n', 1.0),
    ('k * (1 - Om) * (m * B)**2 * A', 0.0), ('k * (1 - Om) * (m * B)**n * A', 0.0)])
def test_rate_with_fixed_negative_factors_stays_off(solver, policy, rate, product):
    model = _batch(solver, {'A': 0.0, 'P': 0.0, 'B': 1.0}, rate, {'A': '1 - R', 'P': 'R'}, {**SIGNED, 'k': 1e9},
                   policy=policy)
    assert_allclose(_end(model)['P'], product, rtol=1e-2, atol=2e-6)


@pytest.mark.parametrize('solver', BACKENDS)
@pytest.mark.parametrize('coupling', ('operator_split', 'monolithic'))
@pytest.mark.parametrize('policy', ('clip', 'raise'))
def test_fixed_factor_that_changes_its_sign_with_depth(solver, coupling, policy):
    column = Column(1.0, 0.25, 0.5, 0.1, coupling=coupling, streaming=True, negative_policy=policy, **_options(solver))
    for name in 'AP':
        column.add_species(theta=1.0, name=name, init_conc=0.0, mobile=False)
    column.add_species(1.0, 'Z', 1.0, 1.0, 0.0, 'neumann', 0.0, 'neumann')
    column.constants.update(k=1e8, f=np.linspace(-1, 1, column.N))
    column.rates['R'] = 'k * f * A'
    column.dcdt.update(A='1 - R', P='R')
    for _ in range(5):
        column.step(0.1)
    assert_allclose(column.profiles['P'], [0, 0, 0, 0.5, 0.5], rtol=0, atol=1e-6)


@pytest.mark.parametrize('base', ('k * A', 'k * A**2', 'k * (A + 1)**2'))
def test_nested_product_compiles_to_a_short_program(base):
    functions = {'f0': base, **{f'f{i}': f'f{i - 1} * f{i - 1}' for i in range(1, 15)}}
    model = _batch(METHODS[0], {'A': 0.0}, 'f14', {'A': '-R'}, {'k': 1.0}, functions=functions, policy='raise')
    assert len(model._batched_program()[1].ir.nodes) < 1000


# A species that is fed and consumed far below atol. Without a slope at the stored value each step would add product.
# A constant with the name of the rate keeps the old reads, so the store must keep 1e-16 too.
@pytest.mark.parametrize('solver', BACKENDS)
@pytest.mark.parametrize('constant', ('unused', 'R'))
def test_fast_sink_of_a_fed_species_creates_no_product(solver, constant):
    model = _batch(solver, {'A': 0.0, 'P': 0.0}, 'k * A', {'A': 'supply - R', 'P': 'R'},
                   {'k': 1e3, 'supply': 1e-7, constant: 8.314}, tend=10.0)
    assert_allclose(sum(_end(model).values()), 1e-6, rtol=0, atol=1e-6)


# 2. One decision for each species: the positions that keep the read of 1e-16.
@pytest.mark.parametrize('rate, singular', [
    ('k * A', ''), ('k * A**2 * exp(-B) + abs(A)', ''), ('k * where(A > B, A - B, 0)', ''),
    ('A / (K + A) * B / (K + B)', ''), ('1 / (1 + A * B)', ''), ('A / (K + A + B)', ''),
    ('log(A)', 'A'), ('B * log10(1 + A)', 'A'), ('sqrt(A)', 'A'), ('A**0.5', 'A'), ('A**-1', 'A'), ('A**n * B', 'A'),
    ('(A - K)**n', 'A'), ('B / A', 'A'), ('1 / (A * B)', 'AB'), ('1 / (A * (K + B))', 'A'), ('1 / (A - B)', 'AB'),
    ('A % K', 'A'), ('A // K', 'A'), ('A if B > 0 else 0', 'AB'), ('where(A > 0 and K > 0, 1, 0)', 'A'),
    ('A / (A + B)', 'AB'), ('A / (A + 1e-20)', 'A'), ('where(A > 1e-20, 1, 0)', 'A'), ('A[0]', 'A'),
    ('A / (A + 10**(-20))', 'A'), ('1 / (A + B + 0)', 'AB'), ('A / (A + 1e-20 * 1e14)', ''),
    ('where(A > small, 1, 0)', 'A'), ('where(A > 2 * small, 1, 0)', 'A'), ('A / (A + small * 1e14)', ''),
    ('1 / ((2 + 2 * B) / 2)', ''), ('1 / (A * B / 2)', 'AB'), ('where(A > tiny, 1, 0)', 'A'),
    ('A / (A + 2.220446049250313e-16)', 'A'), ('A / (A + 1e-14)', ''), ('where(A > 1e-14, 1, 0)', ''),
    ('heaviside(A, 0)', 'A'), ('B * f', 'A'), ('B / g', 'AB'), ('where(f > 0, B, 0)', 'A'),
    ('where(A > sqrt(1e-40), 1, 0)', 'A'), ('A / (A + 2 * root)', 'A'), ('where(A > 2 * root, 1, 0)', 'A'),
    ('A / (A + np.exp(-50))', 'A'), ('A / (A + sqrt(1e-4))', ''), ('where(A > exp(-1), 1, 0)', ''),
    ('A / (A + np.power(10.0, -20))', 'A'), ('A / (A + np.finfo(np.float64).tiny)', 'A'), ('A / (A + np.pi)', ''),
    ('A / (A + np.power(10.0, -6))', ''), ('A / (A + np.random.random())', 'AB'),  # not evaluated
    # Species that a comparison weighs against each other share the decision.
    ('log(A) * where(A > B, 1, 0)', 'AB'), ('log(A) * where(K + B >= f, 1, 0)', 'AB'),
    ('log(A) * where(A - B > K, 1, 0)', 'AB'), ('log(A) * where(d > 0, 1, 0)', 'AB'),
    ('log(B) * where(A / B > K, 1, 0)', 'AB'), ('log(A) * where(A * B / K > 1, 1, 0)', 'A'),
    ('log(A) * where(A + K * B > 0, 1, 0)', 'AB'), ('log(A) * where(-B + A > 0, 1, 0)', 'AB'),
    ('where(A * (1 / B) > K, 1, 0)', 'AB'), ('where(A * B**-1 > K, 1, 0)', 'AB'),
    ('log(A) * where(A * B / K - 1 > 0, 1, 0)', 'A'),
    ('log(A) * where(B - K > 0, A, 0)', 'A'), ('log(A) * (A - B)', 'A'),
    # A function of a species or a constant is not a number, also inside a comparison or a power.
    ('B / (1 - (alias < 5) + B)', 'AB'), ('B / (1 - alias**0 + B)', 'AB'),
    ('where(A > 1e-20 * (named != 0), 1, 0)', ''), ('where(A > 1e-20 * named**0, 1, 0)', ''),
    ('where(A > 1e-20 * (big != 10**18), 1, 0)', 'A'), ('A / (A + K * exp(-40))', 'A'),
    ('where(A > 1e-20 * (undefined != 0), 1, 0)', 'A'),
])
def test_singular_positions(rate, singular):
    functions = (('f', 'log(A)'), ('g', 'A * B'), ('tiny', '10**(-20)'), ('small', 'tiny'), ('root', 'sqrt(1e-40)'),
                 ('alias', 'A'), ('named', 'K'), ('big', 'abs(10**18 + 1)'),
                 ('undefined', 'exp(1) % sqrt(0)'), ('d', 'A - B'))
    found = _argument_floor.singular_species(frozenset('AB'), functions, (('R', rate),), (('A', '-R'),))
    assert found == frozenset(singular)
    assert _argument_floor.singular_species(frozenset('AB'), (*functions, ('h', rate)), (), (('A', 'h'),)) == found


# A rate that another rate uses counts like a function.
@pytest.mark.parametrize('rate, named, singular', [
    ('where(A * f > K, 1, 0)', '1 / B', 'AB'), ('where(A > f, 1, 0)', '1e-20', 'A')])
def test_singular_positions_in_a_named_rate(rate, named, singular):
    f, r = ('f', named), ('R', rate)
    for functions, rates in (((f,), (r,)), ((), (f, r))):
        found = _argument_floor.singular_species(frozenset('AB'), functions, rates, (('A', '-R'),))
        assert found == frozenset(singular)


# One logarithm anywhere in the model: the rate, the store and the count of a 'clip' species stay as on 4.34.1.
@pytest.mark.parametrize('solver', METHODS)
@pytest.mark.parametrize('extra', ('rate', 'dcdt'))
def test_clip_species_with_a_singular_position_is_as_before(solver, extra):
    model = _batch(solver, {'A': 0.0, 'B': 1.0, 'P': 0.0}, 'k * A / 1e-16', {'A': '0', 'P': 'R'}, {'k': 1.0}, rtol=1e-6)
    if extra == 'rate':
        model.rates['unused'] = 'log(A)'
    else:
        model.dcdt['B'] = '0 * log(A)'
    end = _end(model)
    assert_allclose([end['A'], end['P']], [1e-16, 1.0], rtol=1e-3, atol=0)
    assert model.clamp_count.floor_lifts > 0


@pytest.mark.parametrize('expression', ('B * A - A * log(A)', '-kf * A * (1 - B / (2 * A))'))
def test_clip_species_with_a_singular_position_has_one_read(expression):
    program = {policy: _batch(METHODS[0], {'A': 0.0, 'B': 1.0}, expression, {'A': 'R'}, {'kf': 1.0}, policy=policy,
                              non_negative_rates=False) for policy in ('clip', 'raise')}
    lifted = eval(expression, {'A': 1e-16, 'B': 1.0, 'kf': 1.0, 'log': np.log})
    for policy, expected in (('clip', lifted), ('raise', 0.0)):
        program[policy].solve(verbose=False)
        program[policy].reconstruct_rates()
        assert_allclose(program[policy].estimated_rates['R'][0, 0], expected, rtol=1e-12, atol=0)


# 3. Comparisons and divisors as K + C read 1e-75. Other places read 0.
@pytest.mark.parametrize('rate, expected', [
    ('where(A * 1e74 > 1, 1, 0)', 0.0), ('where(A * 1e76 > 1, 1, 0)', 1.0), ('where(A * B * C * D > 0, 1, 0)', 1.0),
    ('where(A > 0, A, 1)', 0.0), ('A / (K + A)', 0.0), ('B * A / (K + A)', 0.0),
    ('1e-75 / (K + A)', 1.0), ('A + 2', 2.0), ('exp(A) - 1', 0.0),
])
def test_reads_of_an_absent_species(rate, expected):
    assert_allclose(_rates(rate, names='ABCD'), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize('rate, expected', [
    ('where(A > 1e-17, 1, 0)', 1.0), ('A / (A + 1e-16)', 0.0), ('1e-16 / (A + 1e-16)', 0.5), ('1e-16 / A', 1.0),
    ('A * 1e16', 0.0)])
def test_raise_species_with_a_singular_position_reads_as_before(rate, expected):
    assert_allclose(_rates(f'{rate} + 0 * log(A)'), expected, rtol=1e-12, atol=0)


# A 'raise' and a 'clip' species in one fraction read the same value, so each of two absent pools has half of the sum.
@pytest.mark.parametrize('solver', METHODS)
@pytest.mark.parametrize('rate', ('B / (A + B)', 'B / (A + B + 0)'))
def test_absent_pools_with_different_policies_have_the_same_weight(solver, rate):
    model = _batch(solver, {'A': 0.0, 'B': 0.0, 'X': 1.0}, rate, {'X': '-R'}, {})
    model.species['A'].negative_policy = 'raise'
    assert_allclose(_end(model)['X'], 0.5, rtol=1e-12)


# A, B and C are absent, so none is larger, although only A has a guard. The last rate links all three.
@pytest.mark.parametrize('solver', METHODS)
@pytest.mark.parametrize('policy', ('clip', 'raise'))
@pytest.mark.parametrize('rate', ('where(A > B, X, 0)', 'where(A <= B, 0, X)', 'where(A - B > 0, X, 0)',
                                  'where(A + w * B > 0, X, 0)', 'where(A < B, 0, where(B > C, X, 0))'))
def test_absent_species_compare_as_equal(solver, policy, rate):
    model = _batch(solver, {'A': 0.0, 'B': 0.0, 'C': 0.0, 'X': 1.0}, rate, {'A': '-Q', 'X': '-R'}, {'w': -1.0},
                   policy=policy)
    model.rates['Q'] = 'A / (A + 1e-20)'
    assert _end(model)['X'] == 1.0


# reconstruct_rates() finds the singular position in dcdt too, and reports the rate that was integrated.
@pytest.mark.parametrize('solver', METHODS)
def test_reconstructed_rate_is_the_integrated_one(solver):
    model = _batch(solver, {'A': 0.0, 'P': 0.0}, 'where(A * 1e18 > 1, 1, 0)', {'A': '0', 'P': 'R + sqrt(A)'}, {},
                   tend=0.1, policy='raise')
    assert_allclose(_end(model)['P'], 0.1, rtol=1e-6)
    model.reconstruct_rates()
    assert_array_equal(model.estimated_rates['R'], 1.0)


# An on/off test stays on at zero, so a zero-order sink with a weaker supply does not chatter.
@pytest.mark.parametrize('solver', METHODS)
def test_switch_against_zero_stays_on(solver):
    model = _batch(solver, {'C': 0.0}, 'where(C > 0, k, 0)', {'C': 'feed - R'}, {'k': 1.0, 'feed': 0.3})
    assert _end(model)['C'] <= 1e-6


# 4. Growth needs a start value.
@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('seed', (0.0, 1e-6))
def test_growth_starts_from_the_given_value_only(solver, seed):
    model = _batch(solver, {'B': seed}, 'mu * B * (1 - B)', {'B': 'R'}, {'mu': 2.0}, tend=10.0, rtol=1e-6, atol=1e-10)
    exact = seed * np.exp(20.0) / (1 + seed * (np.exp(20.0) - 1))
    assert_allclose(_end(model)['B'], exact, rtol=1e-3, atol=0)


def _growth_warnings(model, streaming=False):
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        if streaming:
            model.step(0.01)
        else:
            model.solve(verbose=False)
    return [str(item.message) for item in caught if 'only grow from themselves' in str(item.message)]


@pytest.mark.parametrize('method, dcdt, seed, count', [
    ('scipy', 'R - D', 0.0, 1), ('scipy_sequential', 'R - D', 0.0, 1), ('rk4', 'R - D', 0.0, 1),
    ('batched_stiff', '-(D - R)', 0.0, 1), ('batched_stiff', 'R - D', 1e-6, 0), ('batched_stiff', '-D', 0.0, 0),
    ('batched_stiff', 'where(S > 0, R, 0)', 0.0, 1), ('batched_stiff', 'where(S > 0, R, feed)', 0.0, 0),
    ('batched_stiff', '0', 0.0, 0), ('batched_stiff', 'R + feed * S', 0.0, 0), ('batched_stiff', 'L', 0.0, 0),
    ('batched_stiff', '4 * L', 0.0, 0), ('batched_stiff', 'F', 0.0, 0), ('batched_stiff', '4 * R + L', 0.0, 1),
    ('batched_stiff', 'mu * (B + 1e-9)', 0.0, 0), ('batched_stiff', 'mu * B * (B - 1) * (-1)', 0.0, 1),
    ('batched_stiff', '-L', 0.0, 1), ('batched_stiff', '-4 * R', 0.0, 0),
    ('batched_stiff', 'where(S > 0, -D, 0)', 0.0, 0)])
def test_warning_for_growth_from_zero(method, dcdt, seed, count):
    model = _batch((method, None), {'B': seed, 'S': 1.0}, 'mu * B * S / (K + S)', {'B': dcdt, 'S': '-R'},
                   {'mu': 2.0, 'K': 0.1, 'feed': 1e-3}, tend=0.3, non_negative_rates=False)
    model.functions['F'] = '-0.1 * B'
    model.rates.update(D='0.1 * B', L='-0.1 * B')
    messages = _growth_warnings(model)
    assert len(messages) == count and all("['B']" in message for message in messages)


@pytest.mark.parametrize('solver', BACKENDS)
@pytest.mark.parametrize('dcdt, coefficient, count', [
    ('s * R', -1.0, 0), ('s * R', -1, 0), ('s * R', 0.0, 0),
    ('s * R', np.float64(-2.0), 0), ('s * R', 1.0, 1),
    ('s * R', np.array([-1.0, -2.0, -3.0]), 0),
    ('s * R', np.array([0.0, -1.0, 0.0]), 0),
    ('s * R', np.array([-1.0, 0.0, 1.0]), 1),
    ('-s * R', -1.0, 1), ('-s * R', 1.0, 0),
    ('s * R', '-1.0', 1),
])
def test_growth_warning_uses_named_coefficient_sign(solver, dcdt, coefficient, count):
    model = Column(length=1.0, dx=0.5, tend=0.01, dt=0.01, streaming=True, **_options(solver))
    model.add_species('A', theta=1.0, D=1.0, init_conc=0.0, top=Flux(0.0), bottom=Flux(0.0))
    model.constants['s'] = coefficient
    model.rates['R'] = 'A'
    model.dcdt['A'] = dcdt
    assert len(_growth_warnings(model, streaming=True)) == count
    assert_array_equal(model.state['A'], 0.0)


@pytest.mark.parametrize('solver', [*BACKENDS, ('scipy', 'LSODA')])
@pytest.mark.parametrize('rate, dcdt, clamped, count', [
    ('A - 2*A', 'k*R', False, 1),
    ('A - 2*A', '(-1.0)*R', False, 1),
    ('k*A', '-R', True, 0),
    ('A', '+k*R', True, 0),
])
def test_growth_warning_uses_rate_signs(solver, rate, dcdt, clamped, count):
    model = _batch(solver, {'A': 0.0}, rate, {'A': dcdt}, {'k': -1.0},
                   non_negative_rates=clamped)
    assert len(_growth_warnings(model)) == count


@pytest.mark.parametrize('solver', [*BACKENDS, ('scipy', 'LSODA')])
def test_growth_warning_keeps_both_signs_of_a_function(solver):
    model = _batch(solver, {'A': 0.0}, 'A', {'A': '-f'}, {}, functions={'f': 'A - 2*A'})
    assert len(_growth_warnings(model)) == 1


@pytest.mark.parametrize('solver', [*BACKENDS, ('scipy', 'LSODA')])
@pytest.mark.parametrize('dcdt, rate, k, clamped, count', [
    ('k*A*(A-1)**3', 'A', -1.0, True, 1),
    ('R', 'k*A*(A-1)**3', -1.0, True, 1),
    ('k*R*log(Z)', 'A', -1.0, True, 1),
    ('k*R*exp(-Z)', 'A', -1.0, True, 0),
    ('k*R*(1 - Z)**2', 'A', -1.0, True, 0),
    ('k*R*sqrt(Z)/(Z + 1)', 'A', -1.0, True, 0),
    ('-k*R*10**(-Z)', 'A', 1.0, True, 0),
    ('-R', 'k*A*(1 - Z)**2', 2.0, False, 0),
    ('-R', 'k*A*(1 - Z)**n', 2.0, True, 0),
])
def test_growth_warning_uses_factor_signs(solver, dcdt, rate, k, clamped, count):
    model = _batch(solver, {'A': 0.0, 'Z': 0.5}, rate, {'A': dcdt}, {'k': k, 'n': 1.5},
                   non_negative_rates=clamped)
    assert len(_growth_warnings(model)) == count


@pytest.mark.parametrize('solver', (SOLVERS[0], SOLVERS[2]))
@pytest.mark.parametrize('factor, q, count', [
    ('(True and -0.5)', 2.0, 1),
    ('(False or -0.5)', 2.0, 1),
    ('(q > 1.0 and q < 3.0)', 2.0, 0),
    ('q', [-0.5], 1),
    ('q', '-0.5', 1),
], ids=('and-operand', 'or-operand', 'comparisons', 'list', 'text'))
def test_growth_warning_uses_operand_signs(solver, factor, q, count):
    model = _batch(solver, {'A': 0.0, 'Z': 0.5}, 'A', {'A': f'k*A*{factor}'}, {'k': -1.0, 'q': q})
    assert len(_growth_warnings(model)) == count


@pytest.mark.parametrize('solver', (SOLVERS[0], SOLVERS[2]))
@pytest.mark.parametrize('factor, count', [('X', 1), ('f', 1), ('exp(-X)', 0)])
def test_growth_warning_uses_signs_of_an_allow_species(solver, factor, count):
    model = _batch(solver, {'A': 0.0, 'Z': 0.5}, 'A', {'A': f'k*A*{factor}'}, {'k': -1.0})
    model.add_species('X', -0.5, negative_policy='allow')
    if factor == 'f':
        model.functions['f'] = '2.0*X'
    assert len(_growth_warnings(model)) == count


@pytest.mark.parametrize('solver', (SOLVERS[0], SOLVERS[2]))
@pytest.mark.parametrize('total, policy, count', [(-0.5, 'allow', 1), (0.5, 'clip', 0)])
def test_growth_warning_uses_the_sign_of_a_diagnostics_total(solver, total, policy, count):
    model = _batch(solver, {'A': 0.0, 'Z': 0.5, 'pH': 7.0}, 'A', {'A': 'k*A*HS'}, {'k': -1.0})
    model.add_species('T', total, negative_policy=policy)
    model.add_acid(species=['H2S', 'HS'], pKa=[7.0], charge=0, total='T')
    assert len(_growth_warnings(model)) == count


@pytest.mark.parametrize('method', ('rk4', 'butcher5'))
@pytest.mark.parametrize('policy', ('raise', 'clip'))
def test_explicit_solver_growth_warning_reads_a_negative_initial_value(method, policy):
    model = Batch(0.06, 0.02, ode_method=method, negative_tol=0.1)
    model.add_species('A', 0.0)
    model.add_species('X', -0.05, negative_policy=policy)
    model.constants['k'] = -1.0
    model.dcdt['A'] = 'k*A*X'
    messages = _growth_warnings(model)
    assert len(messages) == 1 and "['A']" in messages[0]


def test_growth_warning_accounts_for_negative_equilibrium_ph():
    model = Batch(0.06, 0.02, ode_method='batched_stiff', reaction_backend='numpy', ph_coupling='implicit')
    model.add_species('A', 0.0)
    model.add_species('Cl', 2.0)
    model.add_ion('Cl', charge=-1, read_only=True)
    model.constants['k'] = -1.0
    model.dcdt['A'] = 'k*A*pH'
    messages = _growth_warnings(model)
    assert len(messages) == 1 and "['A']" in messages[0]
    assert model.species['pH'].concentration[0, -1] < 0


@pytest.mark.parametrize('functions, rates', [({'n': '3'}, {}), ({}, {'n': '3'})])
def test_growth_warning_ignores_a_shadowed_constant_exponent(functions, rates):
    assert _argument_floor.grown_from_itself(
        frozenset(('A', 'Z')), functions, rates, {'A': 'k*A*(1 - Z)**n'},
        constants={'k': -1.0, 'n': 2.0},
    ) == ['A']


@pytest.mark.parametrize('dcdt', ('s * R', '-s * R'))
def test_growth_warning_keeps_both_signs_for_a_nan_coefficient(dcdt):
    # A model cannot step with a NaN derivative. Exercise the warning analysis directly.
    assert _argument_floor.grown_from_itself(
        frozenset('A'), {}, {'R': 'A'}, {'A': dcdt}, constants={'s': np.array([-1.0, np.nan])},
    ) == ['A']


@pytest.mark.parametrize('solver', BACKENDS)
def test_growth_warning_allows_later_boundary_supply(solver):
    model = Column(length=1.0, dx=0.5, tend=0.02, dt=0.01, streaming=True, **_options(solver))
    model.add_species('A', theta=1.0, D=1.0, init_conc=0.0, top=Flux(0.0), bottom=Flux(0.0))
    model.rates['R'] = 'A'
    model.dcdt['A'] = 'R'
    messages = _growth_warnings(model, streaming=True)
    assert_array_equal(model.state['A'], 0.0)
    model.set_boundary('A', top=Flux(0.5))
    messages += _growth_warnings(model, streaming=True)
    assert messages == [
        "These species start at 0 and only grow from themselves, so their reactions keep them at 0: ['A']. "
        "Set a small init_conc, for example 1e-6, for a species that should grow."
    ]
    assert np.all(model.state['A'] > 0)


@pytest.mark.parametrize('solver', BACKENDS)
@pytest.mark.parametrize('coefficient, count', [(0.0, 1), (np.zeros(3), 1), (1.0, 0)])
def test_growth_warning_ignores_a_zero_external_source(solver, coefficient, count):
    model = Column(length=1.0, dx=0.5, tend=0.01, dt=0.01, streaming=True, **_options(solver))
    model.add_species('S', theta=1.0, init_conc=0.0, mobile=False)
    model.add_species('X', theta=1.0, init_conc=1.0, mobile=False)
    model.constants.update(k=1.0, z=coefficient)
    model.rates['R'] = '2.0 * S'
    model.dcdt['S'] = 'k * R + z * X'
    assert len(_growth_warnings(model, streaming=True)) == count


@pytest.mark.parametrize('solver', BACKENDS)
def test_growth_warning_keeps_growth_alongside_a_named_loss(solver):
    model = _batch(solver, {'S': 0.0}, '2.0 * S', {'S': 'k * R + j * Q'}, {'k': -1.0, 'j': 1.0})
    model.rates['Q'] = '3.0 * S'
    assert len(_growth_warnings(model)) == 1


@pytest.mark.parametrize('solver', BACKENDS)
def test_named_loss_allows_later_boundary_supply_without_a_growth_warning(solver):
    model = Column(length=1.0, dx=0.5, tend=0.02, dt=0.01, streaming=True, **_options(solver))
    model.add_species('S', theta=1.0, D=1.0, init_conc=0.0, top=Flux(0.0), bottom=Flux(0.0))
    model.constants['k'] = -1.0
    model.rates['R'] = '2.0 * S'
    model.dcdt['S'] = 'k * R'
    assert _growth_warnings(model, streaming=True) == []
    assert_array_equal(model.state['S'], 0.0)
    model.set_boundary('S', top=Flux(0.5))
    assert _growth_warnings(model, streaming=True) == []
    assert np.all(model.state['S'] > 0)


@pytest.mark.parametrize('solver', BACKENDS)
@pytest.mark.parametrize('top', (
    ('flux', ([0.0, 0.01, 0.02], [0.0, 0.0, 1.0])),
    [(0.0, 'flux', 0.0), (0.02, 'flux', 1.0)],
), ids=('table', 'schedule'))
def test_growth_warning_counts_planned_boundary_supply(solver, top):
    model = Column(length=1.0, dx=0.5, tend=0.02, dt=0.01, streaming=True, **_options(solver))
    model.add_species('S', theta=1.0, D=1.0, init_conc=0.0, top=Flux(0.0), bottom=Flux(0.0))
    model.constants['k'] = 1.0
    model.rates['R'] = '2.0 * S'
    model.dcdt['S'] = 'k * R'
    model.set_boundary('S', top=top)
    assert _growth_warnings(model, streaming=True) == []
    assert_array_equal(model.state['S'], 0.0)


# An explicit solver reads the plain value, also in a model that keeps the old reads for the other solvers.
@pytest.mark.parametrize('method', ('rk4', 'butcher5'))
def test_explicit_solver_warns_with_a_repeated_name(method):
    model = _batch((method, None), {'B': 0.0}, 'mu * B', {'B': 'R'}, {'mu': 1.0, 'R': 8.314})
    assert len(_growth_warnings(model)) == 1


@pytest.mark.parametrize('method', ('rk4', 'butcher5'))
def test_explicit_solver_growth_warning_names_a_ph_species(method):
    model = Batch(0.06, 0.02, ode_method=method)
    model.add_species('pH', 0.0)
    model.dcdt['pH'] = 'pH'
    messages = _growth_warnings(model)
    assert len(messages) == 1 and "['pH']" in messages[0]


@pytest.mark.parametrize('method', ('rk4', 'butcher5'))
def test_growth_warning_uses_species_instead_of_same_named_constants(method):
    supplied = _batch((method, None), {'A': 0.0, 'Z': 1.0}, 'A', {'A': 'R + Z'}, {'Z': 0.0})
    assert _growth_warnings(supplied) == []
    assert supplied.species['A'].concentration[0, -1] > 0

    self_growth = _batch((method, None), {'A': 0.0}, 'A', {'A': 'A'}, {'A': -1.0})
    assert len(_growth_warnings(self_growth)) == 1


@pytest.mark.parametrize('top, bottom, partition, count', (
    (Fixed(0.0), Fixed(0.0), False, 1), (Fixed(0.1), Fixed(0.0), False, 0), (Fixed(0.0), Flux(0.1), False, 0),
    (Fixed(lambda t: 0.1 * t), Fixed(0.0), False, 0), (Fixed(0.0), Flux(lambda t: 0.1 * t), False, 0),
    (Fixed(0.0), Fixed(0.0), True, 0), (Reservoir(10.0, conc=0.0), Fixed(0.0), False, 0)))
def test_no_warning_if_a_boundary_or_an_equilibrium_supplies(top, bottom, partition, count):
    reservoir = isinstance(top, Reservoir)
    options = {'ode_method': 'batched_stiff', 'coupling': 'monolithic', 'streaming': True} if reservoir else {}
    model = Column(length=1.0, dx=0.1, tend=0.02, dt=0.01, **options)
    for name, start, ends in (('B', 0.0, (top, bottom)), ('Bs', 0.2, (Fixed(0.2), Fixed(0.2)))):
        model.add_species(name, theta=0.5, D=1.0, init_conc=start, top=ends[0], bottom=ends[1])
    if partition:
        model.add_partition_equilibrium('B', 'Bs', 1.0)
    model.constants['mu'] = 2.0
    model.rates['G'] = 'mu * B'
    model.dcdt['B'] = 'G'
    assert len(_growth_warnings(model, reservoir)) == count


def test_no_warning_for_a_restored_species():
    models = [_batch(METHODS[0], {'B': seed}, 'mu * B', {'B': 'R'}, {'mu': 1.0}, streaming=True) for seed in (1.0, 0.0)]
    models[0].step(0.1)
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        models[1].set_state(models[0].get_state())
        models[1].step(0.1)
    assert_allclose(models[1].state['B'], np.exp(0.2), rtol=1e-3)


# 5. The stored value and the compiled program.
@pytest.mark.parametrize('solver', SOLVERS)
def test_absent_species_stays_at_zero(solver):
    model = _batch(solver, {'A': 0.0, 'P': 0.0}, 'k * A', {'A': '-R', 'P': 'R'}, {'k': 1.0}, rtol=1e-6)
    assert _end(model) == {'A': 0.0, 'P': 0.0}
    assert model.clamp_count.total == model.clamp_count.floor_lifts == 0


# A new logarithm after reset() brings the stored 1e-16 back.
@pytest.mark.parametrize('solver', METHODS)
def test_stored_minimum_follows_the_rates(solver):
    model = _batch(solver, {'A': 0.0}, 'k * A', {'A': '-R'}, {'k': 1.0}, streaming=True)
    model.step(0.1)
    assert model.state['A'] == 0  # never there
    model.reset()
    model.rates['R'] = 'k * A * log(1 + A)'
    model.step(0.1)
    assert_allclose(model.state['A'], 1e-16, rtol=1e-6)


# A square root in a constant keeps 1e-16. The next run with a number must not: the rate would go on without A.
@pytest.mark.parametrize('solver', METHODS)
def test_reads_and_store_follow_the_text_of_a_constant(solver):
    model = _batch(solver, {'A': 0.0, 'P': 0.0}, 'k * A * 1e16', {'A': '0 * R', 'P': 'R'}, {'k': 1.0})
    for k, stored, product in (('sqrt(A)', 1e-16, 1e-8), (1.0, 0.0, 0.0), ('sqrt(A)', 1e-16, 1e-8)):
        model.constants['k'] = k
        end = _end(model)
        assert_allclose([end['A'], end['P']], [stored, product], rtol=1e-6)


# A 'raise' and a 'clip' model need different programs, also after a switch. The set of species is found once each time.
@pytest.mark.parametrize('solver', METHODS)
def test_program_follows_the_policy(solver, monkeypatch):
    model = _batch(solver, {'A': 0.0, 'B': 1.0}, 'kf * A * (1 - B / (Keq * A))', {'A': '-R', 'B': 'R'},
                   {'kf': 1.0, 'Keq': 2.0}, streaming=True, non_negative_rates=False)
    searches, find = [], _argument_floor.singular_species
    monkeypatch.setattr(_argument_floor, 'singular_species', lambda *args: searches.append(1) or find(*args))
    for policy, expected in (('raise', 0.0), ('clip', (1 - np.exp(-0.15)) / 3), ('raise', 0.0)):
        model.species['A'].negative_policy = policy
        model.set_state({'A': [0.0], 'B': [1.0]})
        model.step(0.1)
        assert_allclose(model.state['A'], expected, rtol=1e-3)
        before = len(searches)
        model.step(0.1)
        model.step(0.1)
        assert len(searches) == before


@pytest.mark.parametrize('solver', METHODS)
def test_stored_minimum_follows_the_policy(solver):
    model = _batch(solver, {'A': 0.0}, 'k', {'A': '-R'}, {'k': 1.0}, streaming=True)
    model.step(0.1)
    assert model.state['A'] == 1e-75  # used up
    model.species['A'].negative_policy = 'allow'
    model.step(0.1)
    assert_allclose(model.state['A'], -0.1, rtol=1e-6)


def test_nested_functions_are_read_once():
    functions = {'f0': 'A', **{f'f{i}': f'f{i - 1} * f{i - 1} + f{i - 1} / (1 + f{i - 1})' for i in range(1, 40)}}
    pairs = tuple(functions.items())
    assert _argument_floor.singular_species(frozenset('A'), pairs, (('R', 'f39'),), (('A', '-R'),)) == frozenset()
    assert _argument_floor.grown_from_itself(frozenset('A'), functions, {'R': 'f39'}, {'A': 'R'}) == ['A']


# 6. SciPy. A step that LSODA cannot finish is solved again with BDF.
@pytest.mark.parametrize('solver', (SOLVERS[2], SOLVERS[5]))
@pytest.mark.parametrize('rate, me, options', [
    (AUTO, 1e-13, {'rtol': 1e-6, 'atol': 1e-10}),  # reads 0
    ('k * log(Me * S / Ksp)', 1e-3, {'non_negative_rates': False, 'ksp': 1e-12}),  # reads 1e-16
])
def test_step_that_lsoda_cannot_finish(solver, rate, me, options, monkeypatch):
    repeats, repeat = [], Batch._repeat_with_bdf
    monkeypatch.setattr(Batch, '_repeat_with_bdf', lambda *args: repeats.append(1) or repeat(*args))
    end = _end(_mineral(solver, rate, me=me, **options))
    assert repeats
    assert_allclose(end['MeS'], me, rtol=1e-3, atol=1e-14)


# M runs out, but the rate goes on. 4.34.1 stops here, and a finished run would be wrong.
@pytest.mark.parametrize('solver', (SOLVERS[2], SOLVERS[5]))
def test_repeat_that_overdraws_a_species_raises_the_first_error(solver):
    model = _batch(solver, {'A': 0.0, 'B': 0.03, 'M': 0.0}, 'k * (1 - (Ksp / (A * B))**n)',
                   {'A': '-R', 'B': '-R', 'M': 'R'}, {'k': 5e-5, 'Ksp': 1e-5, 'n': 1.0}, non_negative_rates=False)
    with pytest.raises(desolver.ODESolverError, match='LSODA|evaluations'):
        model.solve(verbose=False)


# A species can start below 0 after transport. The repeat may not take it further down.
@pytest.mark.parametrize('start', (0.0, -0.5))
def test_repeat_does_not_take_a_species_further_below_zero(start):
    def repeat(slope):
        return model._repeat_with_bdf(lambda t, y: np.full_like(y, slope), np.array([start]), error)

    model, error = _batch(METHODS[2], {'A': 0.0}, '0', {'A': 'R'}, {}), desolver.ODESolverError('LSODA fails')
    assert_allclose(repeat(0.1), start + 0.01, rtol=1e-9)
    with pytest.raises(desolver.ODESolverError, match='LSODA fails'):
        repeat(-0.1)


# A valid pH can be below 0. It is not a species that runs out.
@pytest.mark.parametrize('solver', (SOLVERS[2], SOLVERS[5]))
def test_repeat_accepts_a_negative_ph(solver, monkeypatch):
    def without_lsoda(*args, method='LSODA', **kwargs):
        if method == 'LSODA':
            raise desolver.ODESolverError('LSODA fails')
        return integrate(*args, method=method, **kwargs)

    integrate = desolver.ode_integrate_vectorized
    monkeypatch.setattr(desolver, 'ode_integrate_vectorized', without_lsoda)
    monkeypatch.setattr(desolver, 'ode_integrate_scipy', without_lsoda)
    model = _batch(solver, {'A': 1.0, 'P': 0.0, 'Cl': 4000.0, 'DIC': 2.0}, 'k * A', {'A': '-R', 'P': 'R'},
                   {'k': 1.0}, tend=0.1, rtol=1e-6)
    model.add_acid(['CO2', 'HCO3', 'CO3'], [6.35, 10.33], total='DIC')
    model.add_ion('Cl', -1)
    model.set_acid_base_constants(conc_to_molar=1e-3)
    end = _end(model)
    assert end['pH'] < -0.6
    assert_allclose(end['P'], 1 - np.exp(-0.1), rtol=1e-5)


# The repeat is strict: a loose rtol would turn the stop into a wrong value. Each solve has a limit of evaluations.
@pytest.mark.parametrize('method, calls, limits', (
    ('LSODA', ['LSODA', 'BDF', 'LSODA'], [10, 10, 100]), ('BDF', ['BDF'], [])))
def test_error_stays_if_the_repeat_fails(method, calls, limits, monkeypatch):
    def failing(rhs, initial, *args, method, rtol, atol, **kwargs):
        used.append((method, rtol, atol))
        raise desolver.ODESolverError(f'{method} fails')

    used, limited = [], []
    monkeypatch.setattr(desolver, 'ode_integrate_vectorized', failing)
    monkeypatch.setattr(desolver, '_limited', lambda rhs, step, parts=10: limited.append(parts) or rhs)
    model = _mineral(('scipy', method), 'k * Me * log(S)', N=2)
    model.species['Me'].atol = 1e-15
    with pytest.raises(desolver.ODESolverError, match=f'^{method} fails'):
        model.solve(verbose=False)
    assert [call[0] for call in used] == calls and limited == limits
    if method == 'LSODA':
        assert used[1][1] == 1e-6
        assert_allclose(used[1][2], [1e-15, 1e-16, 1e-13, 1e-13] * 2, rtol=1e-12)  # Me, S with a logarithm, MeS, TIME


def test_sequential_solver_keeps_its_first_error(monkeypatch):
    def failing(name):
        def fail(*args, **kwargs):
            raise desolver.ODESolverError(f'{name} fails')
        return fail

    monkeypatch.setattr(desolver, 'ode_integrate_scipy', failing('LSODA'))
    monkeypatch.setattr(desolver, 'ode_integrate_vectorized', failing('BDF'))
    with pytest.raises(desolver.ODESolverError, match='^LSODA fails'):
        _end(_mineral(SOLVERS[5]))


def test_slow_step_that_bdf_cannot_solve_still_ends(monkeypatch):
    """LSODA goes on after the first limit, so a slow model that 4.34.1 solves does not stop."""
    limited, stopped = desolver._limited, []

    def repeat(self, dydt, initial, error):
        stopped.append(1)
        raise error

    monkeypatch.setattr(desolver, '_limited', lambda rhs, step, parts=10: limited(rhs, step, parts, limit=60))
    monkeypatch.setattr(Batch, '_repeat_with_bdf', repeat)
    model = _batch(SOLVERS[2], {'A': 1.0, 'P': 0.0}, 'k * A * (1 + sin(w * TIME))', {'A': '-R', 'P': 'R'},
                   {'k': 1.0, 'w': 300.0}, rtol=1e-8, atol=1e-11)
    end = _end(model)
    assert stopped
    assert_allclose(end['A'], np.exp(-1 - (1 - np.cos(300.0)) / 300), rtol=1e-6)


@pytest.mark.parametrize('solver, stops', ((SOLVERS[2], False), (SOLVERS[5], True)))
def test_invalid_operation_in_the_repeat_is_a_failed_repeat(solver, stops, monkeypatch):
    limited, repeat, repeats = desolver._limited, Batch._repeat_with_bdf, []
    monkeypatch.setattr(desolver, '_limited', lambda rhs, step, parts=10: limited(rhs, step, parts, limit=200))
    monkeypatch.setattr(Batch, '_repeat_with_bdf', lambda *args: repeats.append(1) or repeat(*args))
    model = Batch(36.5, 36.5, rtol=1e-8, atol=1e-10, **_options(solver))
    model.add_species('A', 1.0)
    model.add_species('S', 1.0)
    model.constants.update(k=1e-3, w=2 * np.pi / 0.5176, Smax=1.0)
    model.rates.update(R='k * A', Fill='sqrt(Smax - S)')  # BDF steps S above Smax for its Jacobian
    model.dcdt.update(A='-R + sin(w * TIME)', S='Fill')
    if stops:
        with pytest.raises(desolver.ODESolverError, match='LSODA'):
            model.solve(verbose=False)
    else:
        assert_allclose(_end(model)['S'], 1.0, rtol=1e-12)
    assert repeats


def test_bdf_does_not_step_its_jacobian_across_zero(monkeypatch):
    """Without the slope below zero BDF needs 2408 evaluations here."""
    evaluations, solve = [], desolver.solve_ivp

    def counted(*args, **kwargs):
        result = solve(*args, **kwargs)
        evaluations.append(result.nfev)
        return result

    monkeypatch.setattr(desolver, 'solve_ivp', counted)
    model = build_case('vansjo', 1, 'BDF')
    model.rtol, model.atol = 1e-6, 1e-9
    model.solve(verbose=False)
    assert sum(evaluations) < 1000


@pytest.mark.parametrize('repeat', (False, True))
def test_bdf_reads_no_undefined_memory(repeat, monkeypatch):
    """SciPy leaves rows of its difference table undefined. Random memory must not stop the run."""
    start = desolver.BDF.__init__

    def undefined(self, *args, **kwargs):
        start(self, *args, **kwargs)
        self.D.view(np.uint64)[2:] = 0x7ff4000000000001  # a signalling nan

    def failing(rhs, step, parts=10):
        monkeypatch.setattr(desolver, '_limited', lambda rhs, step, parts=10: rhs)
        raise desolver.ODESolverError('LSODA fails')

    monkeypatch.setattr(desolver.BDF, '__init__', undefined)
    if repeat:
        monkeypatch.setattr(desolver, '_limited', failing)
    model = _batch(SOLVERS[2] if repeat else SOLVERS[3], {'A': 1.0, 'P': 0.0}, 'k * A', {'A': '-R', 'P': 'R'},
                   {'k': 1.0}, rtol=1e-6)
    assert_allclose(_end(model)['P'], 1 - np.exp(-1), rtol=1e-3)


def test_rhs_wrappers():
    for parts in (10, 100):
        limited = desolver._limited(lambda t, y: y, 1.0, parts, limit=2)
        assert [limited(t / parts, 1.0) for t in (0.0, 5.5, 0.1, 1.1, 1.2, 5.6)] == [1.0] * 6  # 2 in each part
        for t in (0.2, 1.3, 5.7):
            with pytest.raises(desolver.ODESolverError, match='more than 2 evaluations'):
                limited(t / parts, 1.0)
    rate = np.array([0.0, 0.0, -2.0, 0.0])
    downhill = desolver._downhill(lambda t, y: rate, np.array([True, True, True, True]))
    assert_array_equal(downhill(0.0, np.array([-1.0, 0.0, -1.0, 1.0])), [-1e-300, 0.0, -2.0, 0.0])


@pytest.mark.parametrize('method', ('BDF', 'Radau', 'RK45'))
def test_allow_species_keep_their_rate(method):
    model = Batch(1.0, 1.0, ode_method='scipy', scipy_method=method)
    model.add_species('A', -1e-301, atol=1e-310, negative_policy='allow')
    model.add_species('P', 0.0)
    model.rates['R'] = 'k'
    model.constants['k'] = 1.0
    model.dcdt.update(A='0', P='R')
    model.solve(verbose=False)
    assert model.species['A'].concentration[0, -1] == -1e-301
