"""ROS3 keeps the supply of a species near zero whose uptake is saturated."""
import warnings
from math import log

import numpy as np
import pytest
from scipy.optimize import brentq

from porousmedialab import Batch, Column, _ros3_numba, rosenbrock
from porousmedialab.desolver import ODESolverError

T, UNIT = 0.1, 1e-6
MONOD, CAPPED = 'V * A / (K + A)', 'where(A > K, V, V * A / K)'


def _known_limit(reason, raises=AssertionError):
    # The test states the right result. It fails as soon as the solver reaches it, so that the mark gets removed.
    return pytest.mark.xfail(strict=True, raises=raises, reason=f'known limit: {reason}')


@pytest.fixture(params=['numpy', 'compiled'])
def backend(request):
    if request.param == 'compiled':
        pytest.importorskip('numba')
    return request.param


def _batch(backend, species, rates, dcdt, constants, *, dt=T, rtol=1e-6, atol=UNIT, own_atol={}, **options):
    model = Batch(max(T, dt), dt, ode_method='batched_stiff', reaction_backend=backend, rtol=rtol, atol=atol, **options)
    for name, value in species.items():
        model.add_species(name, value, **({'atol': own_atol[name]} if name in own_atol else {}))
    model.constants.update(constants)
    model.rates.update(rates)
    model.dcdt.update(dcdt)
    return model


def _solve(model):
    model.solve(verbose=False)
    stats = model.reaction_solver_stats
    if stats.last_backend != model.reaction_backend or stats.fallback_calls:
        pytest.fail('wrong backend or a fallback')
    return stats


def _end(model, name='A'):
    return model.species[name].concentration[0, -1]


def _uptake(backend, rate, F, K, a0=1e-12, V=1.0, **options):
    model = _batch(backend, {'A': a0}, {'R': rate}, {'A': 'F - R'}, dict(F=F, V=V, K=K), **options)
    stats = _solve(model)
    return _end(model), stats


def _exact(rate, F, K, a0=1e-12, V=1.0):
    net, pull = F - V, F * K
    if rate == MONOD:
        def time(a):
            return (a - a0) / net + (K - pull / net) / net * log((pull + net * a) / (pull + net * a0))
        return brentq(lambda a: time(a) - T, a0, a0 + F * T + K, xtol=1e-16)
    reached = -log((pull / V - K) / (pull / V - a0)) * K / V
    return K + net * (T - reached)


def _limit_retries(monkeypatch, limit):
    monkeypatch.setattr(rosenbrock, '_CROSSING_LIMIT', limit)
    source = _ros3_numba.SOURCE
    assert source.count('_CROSSING_LIMIT = 24') == 1
    monkeypatch.setattr(_ros3_numba, 'SOURCE', source.replace('_CROSSING_LIMIT = 24', f'_CROSSING_LIMIT = {limit}'))


@pytest.mark.parametrize('rate', [MONOD, CAPPED], ids=['monod', 'capped'])
@pytest.mark.parametrize('K', [1e-9, 1e-7, 1e-6])
@pytest.mark.parametrize('F', [1.01, 2.0, 6.0])
def test_s1_supply_above_the_uptake_is_kept(backend, rate, K, F):
    value, stats = _uptake(backend, rate, F, K)
    assert value == pytest.approx(_exact(rate, F, K), abs=5 * UNIT)
    assert stats.node_attempts <= 80 and stats.node_crossing_unresolved == 0


@pytest.mark.parametrize('a0, K, V, F', [
    (1.32e-6, 7.12e-6, 33.3, 39.0), (1.77e-6, 2e-6, 6.45, 6.67), (6.9e-6, 7e-6, 1.0, 1.04),
    (1.012e-5, 1.1e-5, 1.0, 1.01), (2.35e-5, 7.55e-5, 32.3, 38.3), (9e-5, 1e-4, 100.0, 102.0)])
def test_s2_start_above_atol(backend, a0, K, V, F):
    value, _ = _uptake(backend, CAPPED, F, K, a0=a0, V=V)
    assert value == pytest.approx(_exact(CAPPED, F, K, a0, V), abs=5 * UNIT)


@pytest.mark.parametrize('K, V, F', [(2e-4, 79.0, 97.0), (6.68e-4, 0.2428, 0.3144)])
def test_s3_uptake_that_ends_far_above_the_trace(backend, K, V, F):
    # The wrong step ends hundreds of atol above zero, so only its start shows the trace.
    value, _ = _uptake(backend, CAPPED, F, K, V=V)
    assert value == pytest.approx(_exact(CAPPED, F, K, V=V), abs=5 * UNIT)


@pytest.mark.usefixtures('older_checks_alone')
@pytest.mark.parametrize('K, V, part, attempts', [
    (3e-6, 1.0, 0.5, 1), (3e-6, 1.0, 0.9, 38), (1e-6, 1.0, 0.3, 1), (3e-7, 100.0, 0.9, 1), (1e-7, 100.0, 0.5, 1)])
def test_s4_stronger_uptake_costs_no_attempts(backend, K, V, part, attempts):
    # These are the attempts without the check.
    value, stats = _uptake(backend, MONOD, part * V, K, V=V)
    assert value == pytest.approx(K * part / (1.0 - part), abs=2 * UNIT)
    assert stats.node_attempts <= attempts


@pytest.mark.parametrize('K, M, b0', [(1e-8, 1e-8, 5e-7), (1e-8, 1e-8, 1.5e-6), (1e-9, 1e-7, 1e-8)])
def test_s5_partner_at_a_trace(backend, K, M, b0):
    # Both supplies are below the uptake. Raising A alone would show no uptake, because B is at a trace.
    model = _batch(backend, {'A': 1e-14, 'B': b0}, {'R': 'V * A / (K + A) * B / (M + B)'},
                   {'A': 'F - R', 'B': 'F - R'}, dict(V=1.0, K=K, M=M, F=0.5))
    assert _solve(model).node_attempts == 1


def test_s6_chain_with_two_steep_uptakes(backend):
    # Each uptake is stronger than its feed. Raised together with A and C, B would feed C at its full rate.
    model = _batch(backend, dict(A=1.89e-9, B=8.58e-18, C=4.74e-15, D=7.18e-12),
                   dict(RA='VA * A / (KA + A)', RB='VB * B / (KB + B)', RC='VC * C / (KC + C)', RD='VD * D / (KD + D)'),
                   dict(A='F - RA', B='RA - RB', C='RB - RC', D='RC - RD'),
                   dict(F=2.99, VA=7.57, KA=3.78e-6, VB=4.25, KB=8.07e-10, VC=4.96, KC=3.2e-6, VD=4.87, KD=3.86e-9),
                   dt=T / 20, rtol=1e-3)
    # In the first call, the node goes back to its single step after 200 attempts with the test at the end of a step.
    assert _solve(model).node_attempts <= 44 + 201
    for name, K, V in (('A', 3.78e-6, 7.57), ('C', 3.2e-6, 4.96)):
        assert _end(model, name) == pytest.approx(K * 2.99 / (V - 2.99), abs=UNIT)


def test_s7_substrate_inhibition_below_atol(backend):
    # The balance at 0.005 atol is stable. Above 1.03 atol the uptake is weaker than the supply.
    model = _batch(backend, {'A': 1e-14}, {'R': 'V * A / (K + A + A * A / Ki)'}, {'A': 'F - R'},
                   dict(V=1.0, F=0.532, K=5e-9, Ki=1.18e-6))
    _solve(model)
    assert _end(model) == pytest.approx(5.7e-9, abs=1e-8)


def test_s8_own_atol_of_the_species(backend):
    # With the atol of the model, 1e-3, the supply of A would be too small to matter.
    model = _batch(backend, {'A': 1e-15, 'S': 1.0}, {'R': MONOD}, {'A': 'F - R', 'S': '0'},
                   dict(F=3e-3, V=1e-3, K=1e-9), atol=1e-3, own_atol={'A': 1e-8})
    _solve(model)
    assert _end(model) == pytest.approx(2e-4, abs=1e-7)


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
def test_s9_column(backend, splitting):
    def column(atol):
        model = Column(length=0.9, dx=0.1, tend=T, dt=T / 4, w=0, ode_method='batched_stiff', splitting=splitting,
                       reaction_backend=backend, rtol=1e-6, atol=atol)
        model.add_species('A', theta=1.0, D=1e-3, init_conc=1e-14)
        model.constants.update(F=np.linspace(0.5, 3.0, 10), V=1.0, K=1e-7)
        model.rates['R'] = MONOD
        model.dcdt['A'] = 'F - R'
        _solve(model)
        return model.A.concentration[:, -1]

    # An atol below K / 3 resolves the uptake.
    np.testing.assert_allclose(column(UNIT), column(1e-10), rtol=0, atol=5 * UNIT)


@pytest.mark.usefixtures('older_checks_alone')
@pytest.mark.parametrize('limit, unresolved, rejected', [(0, 1, 0), (1, 1, 1)])
def test_s10_used_up_budget_is_counted(monkeypatch, backend, limit, unresolved, rejected):
    _limit_retries(monkeypatch, limit)
    _, stats = _uptake(backend, CAPPED, 2.0, 1e-7)
    assert (stats.node_crossing_unresolved, stats.node_rejected) == (unresolved, rejected)


def test_s11_a_second_pass_has_a_new_budget(monkeypatch, backend):
    # X runs out and is clipped. The solver starts the call again without the clip.
    _limit_retries(monkeypatch, 7)
    model = _batch(backend, {'A': 1e-14, 'X': 0.01}, {'R': MONOD}, {'A': 'F - R', 'X': '-V'},
                   dict(F=2.0, V=1.0, K=1e-8), negative_policy='clip', non_negative_rates=False, ode_max_substeps=20)
    with pytest.warns(RuntimeWarning, match='solved again'):
        stats = _solve(model)
    assert _end(model) == pytest.approx(0.1, abs=5 * UNIT)
    assert stats.node_positivity_rejected > 0


@pytest.mark.usefixtures('older_checks_alone')
def test_s12_a_failed_node_starts_over_without_retries(monkeypatch, backend):
    # Three attempts are too few to keep the supply, one is enough without retries.
    def solve(supply):
        model = Column(length=0.2, dx=0.1, tend=T, dt=T, w=0, ode_method='batched_stiff', reaction_backend=backend,
                       rtol=1e-6, atol=UNIT, ode_max_substeps=3)
        model.add_species('A', theta=1.0, init_conc=1e-14, mobile=False)
        model.constants.update(F=supply, V=1.0, K=1e-7)
        model.rates['R'] = CAPPED
        model.dcdt['A'] = 'F - R'
        stats = _solve(model)
        return model.A.concentration[:, -1], stats

    values, stats = solve(np.array([2.0, 0.5, 0.8]))
    assert (stats.node_attempts, stats.max_node_attempts, stats.node_crossing_unresolved) == (6, 4, 1)
    _limit_retries(monkeypatch, 0)
    without, stats = solve(np.array([2.0, 0.5, 0.8]))
    assert (stats.node_attempts, stats.node_crossing_unresolved) == (3, 1)
    np.testing.assert_array_equal(values, without)


def test_s13_growth_without_an_uptake_costs_no_evaluations(backend):
    model = _batch(backend, {'A': 1e-5}, {'R': 'a * A * (1 - A)'}, {'A': 'R'}, dict(a=60.0))
    stats = _solve(model)
    assert stats.rhs_node_evals == stats.node_attempts + stats.node_accepted + 1  # the end of the last step


@pytest.mark.parametrize('extra, dt, F, K', [
    ('sqrt(5e-8 - A)', T, 0.5, 1e-8), ('where(A > 5e-8, exp(1e10 * A), 0)', T, 0.5, 1e-8),
    ('where(A > 1e-6, exp(1e10 * A), 0)', T, 1.000005, 1e-14),
    ('where(A > 5e-8, where(A < 1e-6, exp(2e10 * A), 1), 0)', T, 0.5, 1e-8),
    ('where(A > 5e-8, 1e308, 0)', 10.0, 0.5, 1e-8)],
    ids=['nan', 'inf', 'inf in the first probe', 'inf in the second probe', 'overflow of the scaled rate'])
def test_s14_an_invalid_probe_keeps_the_step(backend, extra, dt, F, K):
    # Only the probes reach a value of A where the rate is no finite number.
    model = _batch(backend, {'A': 1e-14}, {'R': MONOD, 'Q': extra}, {'A': 'F - R + Q'},
                   dict(F=F, V=1.0, K=K), dt=dt, non_negative_rates=False)
    assert _solve(model).node_attempts == 1


@pytest.mark.parametrize('rate, first, slope, expected', [
    (CAPPED, 1.7, -10.0, 0.02), (MONOD, 1.7, -10.0, 0.02), (MONOD, 0.7, 10.0, 0.0245063)])
def test_s15_supply_that_changes_inside_the_step(backend, rate, first, slope, expected):
    # The supply X passes the uptake V = 1 inside the step.
    model = _batch(backend, {'A': 1e-14, 'X': first}, {'R': rate}, {'A': 'X - R', 'X': 'g'},
                   dict(V=1.0, K=1e-8, g=slope))
    _solve(model)
    assert _end(model) == pytest.approx(expected, abs=5 * UNIT)


@pytest.mark.usefixtures('older_checks_alone')
@pytest.mark.parametrize('extra, attempts', [('0', 21), ('1e-3 * sqrt(1e-7 - A)', 14)], ids=['attempts', 'invalid'])
def test_s16_retries_that_fail_are_given_up(backend, extra, attempts):
    # The step ends with B slightly too high, so both probes see less uptake of A than there is. The smaller steps
    # then alternate around zero until the attempt limit, or until A passes 1e-7 and the square root is invalid.
    model = _batch(backend, {'A': 1e-14, 'B': 1e-14, 'C': 1.0},
                   {'R': 'V * A / (K + A) * I / (I + B)', 'Q': 'W * B / (M + B)', 'P': extra},
                   {'A': 'F - R', 'B': 'G - Q', 'C': '-P'},
                   dict(F=0.6, G=0.3, V=1.0, W=1.0, K=1e-10, M=5e-8, I=3.6e-8),
                   non_negative_rates=False, ode_max_substeps=20)
    stats = _solve(model)
    assert max(_end(model), _end(model, 'B')) < 0.1 * UNIT
    assert (stats.node_attempts, stats.node_crossing_unresolved) == (attempts, 1)


@pytest.mark.usefixtures('older_checks_alone')
def test_s16_a_start_over_leaves_the_other_cells_alone(backend):
    # The first cell starts over while the second one is still at work.
    def solve(cells):
        model = _batch(backend, {'A': 1e-14, 'B': 1e-14, 'C': 1.0},
                       {'R': 'V * A / (K + A) * I / (I + B)', 'Q': 'W * B / (M + B)', 'P': '1e-3 * sqrt(L - A)'},
                       {'A': 'F - R', 'B': 'G - Q', 'C': '-P'},
                       dict(F=np.array([0.6, 2.0])[cells], G=0.3, V=1.0, W=1.0, K=np.array([1e-10, 1e-6])[cells],
                            M=5e-8, I=np.array([3.6e-8, 1.0])[cells], L=np.array([1e-7, 1.0])[cells]),
                       non_negative_rates=False, N=len(cells))
        return _solve(model).node_attempts

    assert solve([0]) == 14 and solve([1]) > 14
    assert solve([0, 1]) == solve([0]) + solve([1])


@pytest.mark.usefixtures('older_checks_alone')
@pytest.mark.parametrize('supply, rate, F, K, attempts, expected', [
    ('F * (X + Y)', MONOD, 0.8, 1e-7, 1, 2.8e-7), ('F', MONOD + ' * (X + Y)', 1.2, 1e-8, 14, 0.0199980)],
    ids=['no supply that does not exist', 'no uptake that does not exist'])
def test_s17_partners_are_taken_at_one_time(backend, supply, rate, F, K, attempts, expected):
    # X becomes Y inside the step and X + Y stays 1. X from the start with Y from the end would give 1.56.
    model = _batch(backend, {'A': 1e-14, 'X': 1.0, 'Y': 0.0}, {'R': rate},
                   {'A': f'{supply} - R', 'X': '-g', 'Y': 'g'}, dict(F=F, V=1.0, K=K, g=10.0), non_negative_rates=False)
    assert _solve(model).node_attempts <= attempts
    assert _end(model) == pytest.approx(expected, abs=5 * UNIT)


@pytest.mark.usefixtures('older_checks_alone')
def test_s18_starting_over_renews_the_other_budgets(monkeypatch, backend):
    # The clamp of W at Z and the lost supply of A both ask for retries, with one retry each.
    _limit_retries(monkeypatch, 1)
    model = _batch(backend, {'A': 1e-14, 'X': 1.0, 'Y': 0.0},
                   {'R': CAPPED, 'W': 'k * where(X > Z, X - Z, 0)', 'H': 'g'}, {'A': 'F - R', 'X': '-W - H', 'Y': 'W'},
                   dict(F=2.0, V=1.0, K=1e-7, k=10.0, Z=0.999, g=1.0), ode_max_substeps=13)
    stats = _solve(model)
    assert (stats.node_attempts, stats.max_node_attempts, stats.node_crossing_unresolved) == (25, 25, 3)


@pytest.mark.parametrize('species, rates, dcdt, constants', [
    ({'A': 1e-14, 'B': 1e-14}, {'R': MONOD, 'Q': 'W * B / (M + B)'}, {'A': 'F - R', 'B': 'G - Q'},
     dict(F=0.5, V=1.0, K=1e-6, G=1.1, W=1.0, M=1e-8)),
    ({'A': 1e-14, 'B': 1e-14}, {'R': MONOD, 'Q': 'W * B / (M + B) * I / (I + A)'}, {'A': 'F - R', 'B': 'G - Q'},
     dict(F=1.05, V=1.0, K=1e-8, G=0.4, W=1.0, M=1e-8, I=5e-8))], ids=['second species', 'uptake inhibited by A'])
def test_s19_both_backends_take_the_same_steps(species, rates, dcdt, constants):
    pytest.importorskip('numba')
    ends, work = [], []
    for engine in ('numpy', 'compiled'):
        model = _batch(engine, species, rates, dcdt, constants)
        stats = _solve(model)
        ends.append([_end(model, name) for name in species])
        work.append((stats.node_attempts, stats.node_accepted, stats.rhs_node_evals, stats.jac_node_evals))
    assert work[0] == work[1]
    np.testing.assert_allclose(*ends, rtol=0, atol=0.01 * UNIT)


@pytest.mark.parametrize('order', [[0, 1], [1, 0]])
def test_s20_a_probe_outside_the_domain_does_not_stop_the_run(order):
    # In one cell the probes raise A above L, where NumPy cannot evaluate the power. The other cell loses supply.
    model = _batch('numpy', {'A': 1e-14, 'B': 1.0}, {'R': MONOD, 'Q': '10**where(A > L, -1, 0)'},
                   {'A': 'F - R', 'B': '-Q'},
                   dict(F=np.array([0.5, 2.0])[order], V=1.0, K=1e-8, L=np.array([5e-8, 1.0])[order]), N=2)
    _solve(model)
    np.testing.assert_allclose(model.species['A'].concentration[order, -1], [1.46e-8, 0.1], rtol=0, atol=5 * UNIT)


def test_s21_both_backends_name_the_same_failed_node(backend):
    # X runs out in all cells. The first cell loses supply too, starts over and fails later than the others.
    model = Column(length=0.2, dx=0.1, tend=T, dt=T, w=0, ode_method='batched_stiff', reaction_backend=backend,
                   rtol=1e-6, atol=UNIT, ode_max_substeps=3, negative_policy='raise', non_negative_rates=False)
    for name, value in (('A', 1e-14), ('X', 0.05)):
        model.add_species(name, theta=1.0, init_conc=value, mobile=False)
    model.constants.update(F=np.array([2.0, 0.5, 0.5]), V=1.0, K=1e-7)
    model.rates['R'] = CAPPED
    model.dcdt.update(A='F - R', X='-V')
    with pytest.raises(ODESolverError, match='attempt_limit at node 1'):
        model.solve(verbose=False)


def _curved_and_starved(backend, attempts):
    # The clamp of P has a product as its argument, so ROS3 takes steps again as two halves. A loses supply.
    model = _batch(backend, {'A': 1e-14, 'Fe': 1.0, 'S': 1.0 + 1e-9, 'M': 0.2},
                   {'R': CAPPED, 'P': 'k * (Fe * S - Z)'}, {'A': 'F - R', 'Fe': 'u - P', 'S': 'v - P', 'M': 'P'},
                   dict(F=2.0, V=1.0, K=1e-7, k=1e6, Z=1.0, u=1.5, v=0.5), rtol=1e-3, ode_max_substeps=attempts)
    stats = _solve(model)
    assert _end(model, 'M') == pytest.approx(0.29875, abs=2e-4)
    return _end(model), (stats.node_attempts, stats.max_node_attempts, stats.node_crossing_unresolved)


@pytest.mark.usefixtures('older_checks_alone')
@pytest.mark.parametrize('limit, attempts, counters', [
    (1, 4096, (37, 37, 0)), (0, 4096, (35, 35, 1)), (0, 40, (28, 28, 2)), (1, 29, (54, 54, 5))],
    ids=['one retry for lost supply', 'no retries for lost supply', 'no retries left', 'start over'])
def test_s22_curved_clamp_and_lost_supply_have_their_own_retries(monkeypatch, backend, limit, attempts, counters):
    # The start over renews the retries of the clamp.
    _limit_retries(monkeypatch, limit)
    value, work = _curved_and_starved(backend, attempts)
    assert work == counters
    if not counters[-1]:
        assert value == pytest.approx(0.1, abs=1e-4)


@pytest.mark.usefixtures('older_checks_alone')
def test_s22_supply_is_kept_in_a_step_with_an_unresolved_clamp(monkeypatch, backend):
    # The clamp has no retry at all.
    control, source, half = rosenbrock._Integration._control_curved, _ros3_numba.CURVED_SOURCE, 'if 2 * tries < limit'
    assert source.count(half) == 1
    monkeypatch.setattr(rosenbrock._Integration, '_control_curved', lambda self, *args: control(self, *args[:-1], 0))
    monkeypatch.setattr(_ros3_numba, 'CURVED_SOURCE', source.replace(half, 'if tries < 0'))
    value, (*_, unresolved) = _curved_and_starved(backend, 4096)
    assert unresolved > 0 and value == pytest.approx(0.1, abs=1e-4)


@pytest.mark.usefixtures('older_checks_alone')
@pytest.mark.parametrize('limit, rtol, constants, end, counters', [
    (24, 1e-3, dict(F=1.5, K=3e-9, k=1e3, u=0.02, v=-0.05), 0.05, (11, 0)),
    (0, 1e-3, dict(F=1.5, K=3e-9, k=1e3, u=0.02, v=-0.05), 0.0368, (18, 1)),
    (24, 1e-4, dict(F=1.4, K=1.3e-8, k=12.0, u=-0.037, v=-0.27), 0.04, (29, 0))],
    ids=['retry', 'no retry left', 'kept end is close enough'])
def test_s22_supply_is_checked_at_the_end_of_the_halves(monkeypatch, backend, limit, rtol, constants, end, counters):
    # One step, a curved clamp and a starved A. The two ends agree within the tolerance, so the step keeps its halves.
    # First model: both ends miss 6000 units of A. Last model: the whole step misses 2.5 units, the halves 1.6.
    _limit_retries(monkeypatch, limit)
    model = _batch(backend, {'A': 1e-14, 'Fe': 1.0, 'S': 1.0 + 1e-9, 'M': 0.2},
                   {'R': MONOD, 'P': 'k * (Fe * S - Z)'}, {'A': 'F - R', 'Fe': 'u - P', 'S': 'v - P', 'M': 'P'},
                   dict(V=1.0, Z=1.0, **constants), rtol=rtol)
    stats = _solve(model)
    assert (stats.node_attempts, stats.node_crossing_unresolved) == counters
    assert _end(model) == pytest.approx(end, abs=1e-4)


@pytest.mark.parametrize('rate, atol', [(CAPPED, 1e-5), (MONOD, UNIT), (CAPPED, UNIT), (CAPPED, 1.8e-6)])
def test_s23_piecewise_uptake(backend, rate, atol):
    # The start is 19, 190, 190 and 106 atol, always just below K. The check for lost supply covers only the first
    # case. The curvature test finds the third one, and the test at the end of the step the last one.
    model = _batch(backend, {'A': 1.9e-4}, {'R': rate}, {'A': 'F - R'}, dict(F=101.0, V=100.0, K=2e-4), atol=atol)
    _solve(model)
    assert _end(model) == pytest.approx(_exact(rate, 101.0, 2e-4, 1.9e-4, 100.0), abs=5 * atol)


def _falling(backend, **options):
    # The supply X falls from 1.9 to 0.05. A grows to 0.022 and is used up again before the end.
    return _batch(backend, {'A': 1e-14, 'X': 1.9}, {'R': MONOD}, {'A': 'X - R', 'X': 'g'},
                  dict(V=1.0, K=1e-6, g=-18.5), **options)


@pytest.mark.parametrize('options', [
    dict(negative_policy='clip'), dict(negative_policy='raise'), dict(negative_policy='raise', negative_tol=0.0),
    pytest.param(dict(negative_policy='allow'), marks=_known_limit('no floor stops the step below zero'))],
    ids=['clip', 'raise', 'zero tolerance', 'allow'])
def test_s24_supply_that_falls_below_the_uptake(backend, options):
    model = _falling(backend, **options)
    _solve(model)
    assert _end(model) == pytest.approx(5.27e-8, abs=0.01 * UNIT)


@pytest.mark.usefixtures('older_checks_alone')
def test_s25_a_node_starts_over_before_it_gives_up_the_clip_floor(backend):
    # The run has positivity rejections, but the pass without retries completes. There is no repeat without the floor.
    model = _falling(backend, ode_max_substeps=32)
    with warnings.catch_warnings():
        warnings.filterwarnings('error', message='.*solved again')
        stats = _solve(model)
    assert (stats.node_attempts, stats.node_positivity_rejected, stats.node_crossing_unresolved) == (33, 4, 1)


@pytest.mark.usefixtures('older_checks_alone')
@pytest.mark.parametrize('limit, counters', [(20, (53, 12, 1)), (4, (13, 6, 2))], ids=['three passes', 'four passes'])
def test_s25_both_floors_can_start_over(backend, limit, counters):
    # Attempts: 20 + 20 + 13, and 4 + 4 + 4 + 1.
    model = _batch(backend, {'A': 1e-14, 'X': 0.01}, {'R': MONOD}, {'A': 'F - R', 'X': '-V'},
                   dict(F=2.0, V=1.0, K=1e-8), non_negative_rates=False, ode_max_substeps=limit)
    with pytest.warns(RuntimeWarning, match='solved again'):
        stats = _solve(model)
    assert (stats.max_node_attempts, stats.node_positivity_rejected, stats.node_crossing_unresolved) == counters
