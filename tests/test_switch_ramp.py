"""ROS3 on the threshold of a switch: the rates of both sides are mixed (NumPy backend).

Here a ramp starts as soon as it is due. test_switch_passes.py tests when a call gets that far.
"""

import numpy as np
import pytest
from scipy.integrate import solve_ivp

from porousmedialab import Batch, Column, _switches, reaction_ir, rosenbrock

SUPPLY, UPTAKE, K = 1.0, 5.0, 0.05
SPELLINGS = [
    'where(O > K, 1, 0)', '(O >= K)', 'where(K < O, 1, 0)', '(1 - (O <= K))', '(~(O < K))',
    'where(2 * O - 2 * K > 0, 1, 0)', 'where(-O > -K, 0, 1)', 'where(O / K > 1, 1, 0)', 'where(log(O) > log(K), 1, 0)',
    'where(O**2 > K**2, 1, 0)',
    'where((O > K) & (O > 0.5 * K), 1, 0)', 'where(where(O > K, 1, 0) > 0.5, 1, 0)', '(O > K) * (K < O)',
    'where(O > K, 1, 0)**2',
]


def unit(value):
    return 1e-6 + 1e-3 * abs(value)


@pytest.fixture(autouse=True)
def at_once(monkeypatch):
    """Each call starts with its last pass, which has ramps."""
    monkeypatch.setattr(_switches, 'FIRST', _switches.LAST)


@pytest.fixture
def started(monkeypatch):
    """The nodes that got a ramp, in the order of their start."""
    nodes, begin = [], _switches.Ramps._begin

    def spy(self, constants, switches, places, *state):
        begun = begin(self, constants, switches, places, *state)
        nodes.extend(places[begun].tolist())
        return begun

    monkeypatch.setattr(_switches.Ramps, '_begin', spy)
    return nodes


def batch(rates, dcdt, start, steps=10, dt=0.1, constants=None, functions=None, **options):
    model = Batch(steps * dt, dt, ode_method='batched_stiff', reaction_backend='numpy', streaming=True, **options)
    for name, value in start.items():
        model.add_species(name, init_conc=value)
    model.constants.update({'a': SUPPLY, 'k': UPTAKE, 'K': K, **(constants or {})})
    model.functions.update(functions or {})
    model.rates.update(rates)
    model.dcdt.update(dcdt)
    stats = [model.step(dt).reaction_solver_stats for _ in range(steps)]
    return model, stats


def work(stats):
    return [(s.node_attempts, s.node_rejected, s.node_repeated, s.rhs_node_evals, s.jac_node_evals) for s in stats]


@pytest.mark.parametrize('switch', SPELLINGS)
def test_uptake_takes_the_supply_on_the_threshold(switch, started):
    model, _ = batch({'R': 'k * ' + switch}, {'O': 'a - R', 'P': 'R'}, {'O': 0.06, 'P': 0.0})
    assert started
    assert model.profiles['O'][0] == pytest.approx(K, abs=0.05 * unit(K))
    assert model.profiles['P'][0] == pytest.approx(0.06 + SUPPLY - K, abs=unit(1.0))


@pytest.mark.parametrize('second', SPELLINGS)
def test_all_rates_with_one_threshold_have_one_share(second, started):
    model, _ = batch({'R1': 'k * where(O > K, 1, 0)', 'R2': '2 * k * ' + second, 'R3': '3 * where(O > K, 0, 1)'},
                     {'O': 'a - R1 - R2', 'P1': 'R1', 'P2': 'R2', 'P3': 'R3'},
                     {'O': K, 'P1': 0.0, 'P2': 0.0, 'P3': 0.0})
    y = {name: values[0] for name, values in model.profiles.items()}
    assert started
    assert y['O'] + y['P1'] + y['P2'] == pytest.approx(K + SUPPLY, rel=1e-12)
    assert y['P2'] == pytest.approx(2 * y['P1'], abs=unit(y['P2']))
    assert y['P3'] == pytest.approx(3 * (1 - SUPPLY / 15), abs=unit(3.0))


def test_the_rates_are_mixed_and_not_the_switch(started):
    # s 5 / (1 + 4) + (1 - s) 0 = supply 0.5, so s = 1/2. A mixed switch would give 5 s / (1 + 4 s) = 0.5 and s = 1/6.
    model, _ = batch({'S': '(O > K)', 'R': 'k * S / (1 + 4 * S)', 'Q': 'S'}, {'O': '0.5 * a - R', 'T': 'Q'},
                     {'O': K, 'T': 0.0})
    assert started
    assert model.profiles['T'][0] == pytest.approx(0.5, abs=2 * unit(0.5))


def test_two_thresholds_have_two_shares(started):
    model, _ = batch({'R1': 'k * where(O > K, 1, 0)', 'R2': 'k * where(N > L, 1, 0)', 'B': '(O > K) * (N > L)'},
                     {'O': 'a - R1', 'N': '2 * a - R2', 'P1': 'R1', 'P2': 'R2', 'C': 'B'},
                     {'O': K, 'N': 0.3, 'P1': 0.0, 'P2': 0.0, 'C': 0.0}, constants={'L': 0.3})
    y = {name: values[0] for name, values in model.profiles.items()}
    assert started
    assert [y['P1'], y['P2']] == pytest.approx([SUPPLY, 2 * SUPPLY], abs=unit(2.0))
    assert y['C'] == pytest.approx(0.2 * 0.4, abs=3e-3)


def test_threshold_between_two_species(started):
    model, _ = batch({'R': 'k * where(O > b * N, 1, 0)'}, {'O': 'a - R', 'N': '0.2 * a', 'P': 'R'},
                     {'O': 0.1, 'N': 1.0, 'P': 0.0}, constants={'b': 0.1})
    y = {name: values[0] for name, values in model.profiles.items()}
    assert started
    assert y['O'] == pytest.approx(0.12, abs=1.01 * unit(0.12))
    assert y['P'] == pytest.approx(SUPPLY - 0.02, abs=unit(1.0))


@pytest.mark.parametrize('rates, dcdt', [
    ({'R': 'where(O > K, k * (O - K), 0)'}, {'O': 'a - R'}),  # no jump
    ({'R': 'k * where(TIME > 0.55, 1, 0)'}, {'O': 'R'}),  # the switch cannot act on the time
    ({'R': 'k * where(O == K, 1, 0)'}, {'O': 'a - R'}),  # a point has no duration
    ({'R': 'k * O / (K + O)'}, {'O': 'a - R'}),
])
def test_other_models_stay_as_they_are(rates, dcdt, started, monkeypatch):
    model, stats = batch(rates, dcdt, {'O': 0.2})
    monkeypatch.setattr(rosenbrock, '_RAMPS', False)
    other, expected = batch(rates, dcdt, {'O': 0.2})
    assert not started
    assert np.array_equal(model.profiles['O'], other.profiles['O'])
    assert work(stats) == work(expected)


def test_a_threshold_that_is_passed_once_has_no_ramp(started, monkeypatch):
    start = {'O': np.linspace(0.05, 1.0, 20), 'H': 0.0, 'P': 0.0}
    rates = {'R': '2 * where(O > K, 1, 0)', 'S': 'where(O > K, 0, 1)', 'T': '3 * H * O'}
    dcdt = {'O': '-R - 2 * T', 'H': '0.5 * S - T', 'P': 'R'}
    model, stats = batch(rates, dcdt, start, N=20, constants={'K': 0.02})
    monkeypatch.setattr(rosenbrock, '_RAMPS', False)
    other, expected = batch(rates, dcdt, start, N=20, constants={'K': 0.02})
    assert not started
    assert all(np.array_equal(model.profiles[name], other.profiles[name]) for name in start)
    assert [w[:3] for w in work(stats)] == [w[:3] for w in work(expected)]


def test_a_ramp_changes_only_its_own_node(started):
    rates, dcdt = {'R': 'k * where(O > K, 1, 0)'}, {'O': 'a - R', 'P': 'R'}
    model, _ = batch(rates, dcdt, {'O': np.array([0.06, 40.0, K, 90.0]), 'P': 0.0}, N=4)
    assert set(started) == {0, 2}
    alone, _ = batch(rates, dcdt, {'O': np.array([40.0, 90.0]), 'P': 0.0}, N=2)
    for name in ('O', 'P'):
        assert np.array_equal(model.profiles[name][[1, 3]], alone.profiles[name])


@pytest.mark.parametrize('dt', [1.0, 0.5])
@pytest.mark.parametrize('pulse', ['(TIME > 0.55) * (TIME < 0.62)', '(Y > 1)'])
def test_a_ramp_does_not_miss_a_short_pulse(pulse, dt, started):
    # Y = 1 - (T - 0.55) (T - 0.62) passes its threshold twice. A ramp alone goes on in steps of 0.2 or more.
    model, _ = batch({'R': 'k * (X > 1)', 'S': '0.001 * (X > 1) * ' + pulse},
                     {'X': '0.3 * k - R', 'P': 'R', 'Q': 'S', 'T': '1', 'Y': '1.17 - 2 * T'},
                     {'X': 1.0, 'P': 0.0, 'Q': 0.0, 'T': 0.0, 'Y': 0.659}, steps=round(1 / dt), dt=dt,
                     constants={'k': 0.002})
    assert started
    assert model.profiles['P'][0] == pytest.approx(0.0006, abs=unit(0.0006))
    assert model.profiles['Q'][0] == pytest.approx(0.001 * 0.3 * 0.07, abs=6 * unit(0.001 * 0.3 * 0.07))


@pytest.mark.parametrize('rate, second, start, short', [
    ('3 * where(1 - X >= 0, 1, 0)', '0', 1.0, False),  # one ramp for both comparisons
    ('7 * (Y > 2)', '1 - S', 2.0, False),
    ('7 * (Y > 2)', '0.1 - S', 1.0, True),
    ('X * (TIME > 9)', '0', 1.0, True),
])
def test_only_comparisons_without_a_ramp_make_its_steps_short(rate, second, start, short, started, monkeypatch):
    def attempts():
        _, stats = batch({'R': '5 * (X > 1)', 'S': rate}, {'X': '1 - R', 'Y': second, 'P': 'R', 'Q': 'S'},
                         {'X': 1.0, 'Y': start, 'P': 0.0, 'Q': 0.0}, steps=3, dt=1.0)
        return sum(s.node_attempts for s in stats)
    count = attempts()
    assert started
    monkeypatch.setattr(_switches, '_PARTS', 1)
    assert (count > attempts() + 30) == short


def test_column_holds_oxygen_on_the_threshold(started):
    column = Column(length=1.0, dx=0.05, tend=0.5, dt=0.01, w=0.0, ode_method='batched_stiff', reaction_backend='numpy',
                    streaming=True)
    column.add_species('O', theta=1.0, D=1.0, init_conc=0.3, bc_top_value=0.3, bc_top_type='constant', bc_bot_value=0.0,
                       bc_bot_type='flux')
    column.add_species('P', theta=1.0, D=1e-9, init_conc=0.0, bc_top_value=0.0, bc_top_type='flux', bc_bot_value=0.0,
                       bc_bot_type='flux')
    column.constants.update(k=UPTAKE, K=K)
    column.rates.update(R='k * where(O > K, 1, 0)', I='0.3 - O')
    column.dcdt.update(O='I - R', P='R')
    for _ in range(50):
        column.step(0.01)
    assert len(set(started)) > 10
    deep = column.profiles['O'][10:]
    assert np.all(np.abs(deep - K) < 0.1 * unit(K))


def test_work_of_a_batch_is_the_sum_of_its_cells():
    supply, start = np.linspace(0.3, 3.0, 8), np.linspace(0.02, 0.2, 8)

    def run(a, o, cells):
        return batch({'R': 'k * (O > K)', 'Q': '10 * S * O * (O > K)'}, {'O': 'a - R - Q', 'S': '-Q', 'P': 'R'},
                     {'O': o, 'S': 1.0, 'P': 0.0}, steps=3, dt=1.0, constants={'a': a}, N=cells)[1]
    alone = np.sum([work(run(float(a), float(o), 1)) for a, o in zip(supply, start)], axis=0)
    np.testing.assert_array_equal(work(run(supply, start, 8)), alone)


def test_a_settled_cell_does_not_work_for_its_neighbour():
    # The ramps of the first cell fit their shares to each other in more turns than those of the second one.
    def run(feed, a, b):
        model, stats = batch({'R': 'k * (X > 1)', 'S': 'k * (Y > 2)'},
                             {'X': 'a * k - R + g * S', 'Y': 'b * k - S', 'P': 'R', 'Q': 'S'},
                             {'X': 1.0, 'Y': 2.0, 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0, N=len(feed),
                             constants={'k': 2e-3, 'g': np.array(feed), 'a': np.array(a), 'b': np.array(b)})
        return [model.profiles[name] for name in 'XYPQ'], work(stats)[0]
    pair, count = run([0.4, 0.2], [0.25, 0.3], [0.45, 0.45])
    (one, first), (two, second) = run([0.4], [0.25], [0.45]), run([0.2], [0.3], [0.45])
    assert np.array_equal(pair, np.hstack((one, two)))
    assert count == tuple(np.add(first, second))


@pytest.mark.parametrize('bend', [[0.0, 2e8], [2e8, 0.0]])
def test_a_place_does_not_depend_on_the_neighbours(bend):
    # The place beside the curved threshold needs a second move. The place of the other cell must stay: Y is there just
    # below the range that Q reads.
    def run(bends):
        model, stats = batch({'R': 'k * (X - K + g * (X - K)**3 > 0)', 'S': 'k * (Y > 9e-6) * (Y < 11e-6)'},
                             {'X': '0.5 * k - R', 'Y': '200 * (3e-5 - Y) + 0.5 * k - R', 'P': 'R', 'Q': 'S'},
                             {'X': 3e5, 'Y': 3e-5, 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0, N=len(bends),
                             constants={'K': 3e5, 'k': 2e-4, 'g': np.array(bends)})
        return [model.profiles[name] for name in 'XYPQ'], work(stats)[0]
    pair, count = run(bend)
    (one, first), (two, second) = run(bend[:1]), run(bend[1:])
    assert np.array_equal(pair, np.hstack((one, two)))
    assert count == tuple(np.add(first, second))


# Models of the design review. Each one is exact: a species stays on its threshold, and the turnover is the supply.
@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2, 0.1])
@pytest.mark.parametrize('stock', [0.5, 5.0, 100.0])
def test_the_solution_rests_on_the_threshold_and_not_beside_it(stock, dt):
    # One unit of the stock is up to 0.1. Beside the threshold, the trace product would get or lose a part of it.
    model, _ = batch({'R': '0.001 * (O > K)'}, {'O': '0.0005 - R', 'T': 'R'}, {'O': stock, 'T': 0.0},
                     steps=round(1 / dt), dt=dt, constants={'K': stock})
    assert model.profiles['O'][0] == pytest.approx(stock, abs=1e-3 * unit(stock))
    assert model.profiles['T'][0] == pytest.approx(0.0005, abs=1e-2 * unit(0.0005))


def test_no_species_is_moved_by_more_than_its_unit_along_a_ramp(started):
    # The supply of O falls from 4 to 1, so the share changes. With the unit of O (0.1) as width, T gets a part of it.
    model, _ = batch({'R': 'k * (O > K)', 'S': 'a * (1 + 3 * exp(-TIME))'}, {'O': 'S - R', 'T': 'R', 'P': 'S'},
                     {'O': 100.0, 'T': 0.0, 'P': 0.0}, constants={'K': 100.0, 'a': 1e-3, 'k': 5e-3})
    assert started
    exact = 1e-3 * (1 + 3 * (1 - np.exp(-1.0)))
    assert model.profiles['T'][0] == pytest.approx(exact, abs=unit(exact))


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2, 0.1])
def test_equal_slopes_are_not_one_event(dt, started):
    # A + B rests on its threshold. B is larger than A at every time, so Q stays off.
    model, _ = batch({'R': '0.001 * (A + B > 1)', 'Q': '0.001 * (A > B)'},
                     {'A': '0.0005 - R', 'B': '0.0005 - R', 'P': 'Q', 'T': 'R'},
                     {'A': 0.5 - 1e-8, 'B': 0.5 + 1e-8, 'P': 0.0, 'T': 0.0}, steps=round(1 / dt), dt=dt)
    assert started
    assert model.profiles['P'][0] == 0.0
    assert model.profiles['T'][0] == pytest.approx(0.0005, abs=unit(0.0005))


def test_the_text_decides_beside_a_ramp(started):
    # Both switches have a threshold at K. After 1 / 0.02 the supply is larger than the sink, and X passes 1.1 as well.
    model, _ = batch({'S': 'where(X > 1, 1, 0)', 'G': 'where((X > 1) & ((X - 1) * (X - 1.1) > 0), 1, 0)'},
                     {'X': '0.5 * (1 + TIME / 0.01) - S', 'Q': 'G'}, {'X': 1.0, 'Q': 1.0}, steps=1, dt=1.0)
    assert started
    assert model.profiles['X'][0] == pytest.approx(1 + 0.99**2 / 0.04, abs=unit(25.0))
    late = 0.01 + (4 * 0.1 * 0.01) ** 0.5
    assert model.profiles['Q'][0] == pytest.approx(1 + 1 - late, abs=2 * unit(2.0))


def test_many_calls_that_start_on_the_threshold():
    # Q reads the distance from the threshold. Without the return to the start, each call adds an error to it.
    speeds = np.linspace(0.05, 0.4, 24)
    model, _ = batch({'R': 'b * (X > 1)'}, {'X': '0.5 * b - R', 'Q': 'X - 1'}, {'X': 1.0, 'Q': 0.05}, steps=100, dt=0.1,
                     constants={'b': speeds}, N=24)
    assert model.profiles['Q'] == pytest.approx(0.05, abs=0.1 * unit(0.05))


@pytest.mark.parametrize('away, repeats', [(0.0, [1, 1, 1]), (0.01, [0, 1, 1]), (-0.01, [0, 1, 1])])
def test_only_a_start_on_the_threshold_returns_to_the_start_of_the_call(away, repeats):
    _, stats = batch({'R': 'k * (O > K)'}, {'O': 'a - R', 'P': 'R'}, {'O': K + away, 'P': 0.0}, steps=3, dt=1.0)
    assert [call.node_repeated for call in stats] == repeats
    for call in stats:  # the attempts before the return count against the same limit
        assert call.max_node_attempts == call.node_attempts


@pytest.mark.parametrize('start', [2.0, 3.0, 5.0])
def test_a_start_far_from_a_bent_threshold_does_not_return(start):
    # From 3 K, the tangent of this function leads to its pole at -K.
    model, stats = batch({'R': 'k * O / (0.005 + O) * (O / (O + K) > 0.5)'}, {'O': 'a - R', 'P': 'R'},
                         {'O': start * K, 'P': 0.0}, steps=1, dt=1.0, negative_policy='allow')
    assert stats[0].node_repeated == 0
    assert model.profiles['P'][0] == pytest.approx(start * K + SUPPLY - K, abs=unit(1.0))


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2, 0.1])
def test_two_thresholds_that_meet_at_the_start_only(dt):
    model, _ = batch({'R': '4e-7 * (X > 1)', 'S': '0.01 * (X > 1 + T**2)'},
                     {'X': '2e-7 - R', 'T': '1', 'P': 'R', 'Q': 'S'}, {'X': 1.0, 'T': 0.0, 'P': 0.0, 'Q': 0.0},
                     steps=round(1 / dt), dt=dt)
    assert model.profiles['P'][0] == pytest.approx(2e-7, abs=unit(2e-7))
    assert model.profiles['Q'][0] == pytest.approx(0.0, abs=unit(0.0))


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2, 0.1])
def test_a_solution_at_rest_below_a_threshold(dt, started):
    # At the threshold, both sides lead to it. But X rests 0.3 units below, so it never gets there.
    model, _ = batch({'U': '0.012 * (X > 1)', 'V': '8e4 * (X - 0.9997)**2'},
                     {'X': 'V - 2 * (X - 0.9997) - U', 'P': 'V'}, {'X': 0.9997, 'P': 0.0}, steps=round(1 / dt), dt=dt)
    assert not started
    assert (model.profiles['X'][0], model.profiles['P'][0]) == (0.9997, 0.0)


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2, 0.1])
def test_a_threshold_that_is_only_passed_next_to_one_that_holds(dt, started):
    model, _ = batch({'S0': 'where(X > 2, 1, 0)', 'S1': 'where(Z > 30, 1, 0)'},
                     {'X': '1.1e-3 - 1.5e-3 * S0 - 0.1e-3 * S1', 'Z': '2.1e-3 - 2.05e-3 * S1', 'P': '1e-3 * S0',
                      'Q': '1e-3 * S1'}, {'X': 2.0, 'Z': 30.0, 'P': 0.0, 'Q': 0.0}, steps=round(1 / dt), dt=dt)
    assert started
    assert model.profiles['P'][0] == pytest.approx(2e-3 / 3, abs=unit(2e-3 / 3))
    assert model.profiles['Q'][0] == pytest.approx(1e-3, abs=unit(1e-3))


@pytest.mark.parametrize('policy', ['clip', 'raise'])
@pytest.mark.parametrize('switch', ['(O > K)', 'where(O - K > 0, 1, 0)', '(2 * O > 2 * K)'])
def test_a_threshold_far_below_atol_and_a_supply_that_falls(switch, policy, started):
    model, _ = batch({'G': 'A', 'R': '2 * ' + switch}, {'O': 'G - R', 'A': '-G', 'P': 'R'},
                     {'O': 0.0, 'A': 1.0, 'P': 0.0}, steps=3, dt=1.0, constants={'K': 1e-9}, negative_policy=policy)
    assert started
    assert model.profiles['P'][0] == pytest.approx(1 - np.exp(-3.0), abs=unit(1.0))


@pytest.mark.parametrize('dt', [1.0, 0.2, 0.05])
def test_a_used_up_species_with_a_very_large_slope_next_to_a_ramp(dt, started):
    model, _ = batch({'R': '2 * (X + sqrt(N) > 1)', 'U': '10 * (N > 1e-9)'}, {'X': '1 - R', 'N': '0.5 - U', 'P': 'R'},
                     {'X': 1.0, 'N': 0.1, 'P': 0.0}, steps=round(1 / dt), dt=dt)
    assert started
    assert model.profiles['P'][0] == pytest.approx(1.0, abs=unit(1.0))


@pytest.mark.parametrize('beside', [-100.0, -3.0, -0.1, 0.1, 3.0, 100.0])
def test_a_start_beside_the_threshold(beside, started):
    start = 5.0 + beside * unit(5.0)
    model, _ = batch({'R': 'k * (O > K)'}, {'O': 'a - R', 'T': 'R'}, {'O': start, 'T': 0.0}, constants={'K': 5.0})
    assert started
    assert model.profiles['O'][0] == pytest.approx(5.0, abs=0.05 * unit(5.0))
    assert model.profiles['T'][0] == pytest.approx(start + SUPPLY - 5.0, abs=unit(1.0))


@pytest.mark.parametrize('rate, count', [
    ('where(O > K, k * (O - K), 0)', 0), ('where(O <= K, 0, k * (O / K - 1) * O)', 0), ('where(O > K, O, K)', 0),
    ('where(O > K, k * (O - K) + 1, 0)', 1), ('where(O > K, k * (O - K), 0) * (O > K)', 1),
    ('where(O > K, k * (O - K) / sqrt(O - K), 0)', 1), ('where(O > K, k * (N - K), 0)', 1), ('O > K', 1),
    ('where((O > K) & (N > K), k * (O - K), 0)', 2),
])
def test_only_a_threshold_with_a_jump_is_a_switch(rate, count):
    model, _ = batch({'R': rate}, {'O': 'a - R', 'N': 'a - R'}, {'O': 0.01, 'N': 0.02}, steps=1, dt=1e-6)
    assert len(model._batched_program()[1].ir.switches) == count


def test_a_comparison_can_be_the_whole_equation():
    model, _ = batch({}, {'O': 'O < K', 'P': 'O - K'}, {'O': 0.01, 'P': 1.0}, steps=1, dt=1.0)
    assert len(model._batched_program()[1].ir.switches) == 1


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2, 0.1])
def test_a_share_that_changes_all_the_time(dt, started):
    # One unit of O is 200 units of T, so T shows how far O stays behind the threshold.
    model, _ = batch({'R': 'k * (O > K)', 'S': 'a * (0.1 + 0.8 * TIME)'}, {'O': 'S - R', 'T': 'R'},
                     {'O': 100.0, 'T': 0.0}, steps=round(1 / dt), dt=dt, constants={'k': 1.0, 'K': 100.0})
    assert started
    assert model.profiles['T'][0] == pytest.approx(0.5, abs=unit(0.5))


def test_a_ramp_gets_narrow_step_by_step(started):
    # The same, but the solution comes from above. A narrow ramp from afar takes four times as many attempts.
    model, stats = batch({'R': 'k * (O > K)', 'S': 'a * (0.1 + 0.8 * TIME)'}, {'O': 'S - R', 'T': 'R'},
                         {'O': 100.02, 'T': 0.0}, steps=1, dt=1.0, constants={'k': 1.0, 'K': 100.0})
    assert started == [0]
    assert model.profiles['T'][0] == pytest.approx(0.52, abs=0.5 * unit(0.52))
    assert stats[0].node_attempts < 80


def test_the_ramp_follows_the_share_that_holds_the_solution(started):
    # The share falls from 0.95 to 0.05. The width does not change, so only the middle of the ramp can follow.
    model, _ = batch({'R': 'k * (O > K)', 'S': 'a * (0.05 + 0.9 * exp(-9 * TIME))'}, {'O': 'S - R', 'T': 'R', 'P': 'S'},
                     {'O': 1.0, 'T': 1.0, 'P': 0.0}, steps=1, dt=1.0, constants={'k': 1.0, 'K': 1.0})
    assert started == [0]
    assert model.profiles['O'][0] == pytest.approx(1.0, abs=0.1 * unit(1.0))


def test_two_thresholds_of_one_species(started):
    # X stays at the first threshold and never comes to the second one.
    model, _ = batch({'R': 'k * (X > K)', 'Q': 'k * (X > 1.1 * K)'}, {'X': 'a - R', 'P': 'R', 'Z': 'Q'},
                     {'X': K, 'P': 0.0, 'Z': 0.0})
    assert started
    assert model.profiles['Z'][0] == 0.0
    assert model.profiles['P'][0] == pytest.approx(SUPPLY, abs=unit(SUPPLY))


# Networks that stopped, or were 25 to 5000 units off, without one of the rules for a ramp
TWO_THRESHOLDS = {
    'one common species': (
        {'R': 'k * S / (0.2 + S) * (X >= 0.02)', 'U': '0.085 * Z / (2e-4 + Z) * (X + Z > 0.03)',
         'V': '0.2 * (X + Z >= 0.03)'},
        {'X': '6 - R', 'Z': '0.048 - U', 'S': '-V'}, {'X': 0.007, 'Z': 0.009, 'S': 3.0}, {'k': 1000.0}, 5.0, 'raise',
        {'X': 0.02, 'Z': 0.01, 'S': 3 - 0.2 * 0.576 * (5 - 1 / 48)}),
    'long steps before the second one': (
        {'R': '0.3 * (X >= K)', 'U': 'k * (Z > 0.004) * (X > K)'}, {'X': '0.04 - R', 'Z': '2 - U', 'P': 'U'},
        {'X': 3.0, 'Z': 0.004, 'P': 0.0}, {'k': 330.0, 'K': 2.7}, 5.0, 'clip', {'X': 2.7, 'Z': 0.004, 'P': 10.0}),
    'a species next to zero': (
        {'R': 'k * (X > K)', 'U': '3 * Z / (1e-6 + Z) * where(Z > 1e-7, 1, 0.05)'},
        {'X': '0.4 - R', 'Z': '0.08 - U', 'P': 'R + U'},
        {'X': 0.013, 'Z': 0.00102, 'P': 0.0}, {'k': 3.0, 'K': 0.0125}, 1.0, 'raise',
        {'X': 0.0125, 'Z': 1e-7, 'P': 0.4805 + 0.0010199}),
    'a used-up species': (
        {'R': '6 * (X > K)', 'U': '2.7 * where(Z > 3e-8, (X > K), 0)'}, {'X': '0.2 - R', 'Z': '0.04 - U', 'P': 'U'},
        {'X': 0.2, 'Z': 3e-4, 'P': 0.0}, {'K': 0.1}, 0.2, 'clip', {'X': 0.1, 'Z': 3e-8, 'P': 0.0083}),
    'a species that runs out': (
        {'R': 'k * (Z > 0.1 * X + 0.3)', 'U': '6 * S / (0.01 + S) * where(Z > 0.1 * X + 0.3, 1, 0.1)'},
        {'X': '0.06 - 0.5 * U', 'Z': '0.07 - R', 'S': '-U'}, {'X': 0.02, 'Z': 0.3, 'S': 0.6}, {'k': 0.2}, 5.0, 'raise',
        {'X': 0.02, 'Z': 0.302, 'S': 0.0}),
    'a small share': (
        {'R': '200 * (X > 0.0012)', 'U': 'k * Z / (8.504e-6 + Z) * (X + Z > K)',
         'V': '0.08924 * S / (0.975 + S) * (X + Z > K)'},
        {'X': '0.8 - R + V', 'Z': 'a - U', 'S': '-V', 'P': 'U'}, {'X': 0.001, 'Z': 0.0, 'S': 0.5727, 'P': 0.0},
        {'a': 0.011048, 'k': 0.04443, 'K': 0.0030531}, 1.0, 'clip', {'X': 0.0012, 'Z': 0.0018531, 'P': 0.0091949}),
    'a threshold at zero and one that moves': (
        {'R': '20 * where(X > 7e-9, (Z > 0.6 * X + 0.002), 0)', 'U': '0.8 * where(Z >= 0.6 * X + 0.002, 1, 0.05)'},
        {'X': '0.2 - R', 'Z': '0.2 - U'}, {'X': 0.002, 'Z': 0.002}, {}, 1.0, 'raise', {'X': 7e-9, 'Z': 0.002}),
    'one event in two texts': (
        {'R': '2.9 * (X > K)', 'U': '24 * (X * Y > 3 * K)'}, {'X': '20 - R - U', 'Y': '0 * R', 'P': 'R'},
        {'X': 4.5, 'Y': 3.0, 'P': 0.0}, {'K': 4.5}, 1.0, 'raise', {'X': 4.5, 'P': 58 / 26.9}),
}


@pytest.mark.parametrize('name', TWO_THRESHOLDS)
def test_a_node_on_two_thresholds(name, started):
    rates, dcdt, start, constants, dt, policy, exact = TWO_THRESHOLDS[name]
    model, _ = batch(rates, dcdt, start, steps=1, dt=dt, constants=constants, negative_policy=policy)
    assert started
    for species, value in exact.items():
        assert model.profiles[species][0] == pytest.approx(value, abs=unit(value))


def test_a_solution_that_swings_around_the_threshold(started):
    # Above the threshold, E grows and takes O below it. The swings get smaller until R is the supply.
    model, stats = batch({'R': 'k * E * O / (1e-4 + O)', 'S': '20 * (O > K)', 'D': '20 * E'},
                         {'O': 'a - R', 'E': 'S - D', 'P': 'R'}, {'O': 0.007, 'E': 0.0, 'P': 0.0}, steps=3, dt=1.0,
                         constants={'a': 8e-4, 'k': 3e-3, 'K': 3e-3})
    assert started
    assert model.profiles['O'][0] == pytest.approx(3e-3, abs=unit(3e-3))
    assert model.profiles['E'][0] == pytest.approx(8e-4 * 3.1 / 9e-3, abs=unit(0.28))
    assert sum(s.node_attempts for s in stats) < 900


@pytest.mark.parametrize('O, x, y', [('O', 1.0, 0.0), ('(x * X + y * Y)', 0.2, 0.6), ('(x * X + y * Y)', 0.3, 0.4)])
def test_rounding_is_not_a_jump(O, x, y, started):
    # The switch does not act on O at once, also not if it moves X to Y. The cells differ only by rounding.
    supply = 8e-4 * (1 + 1e-12 * np.random.default_rng(4).uniform(-1, 1, 100))
    rates = {'R': f'k * E * {O} / (1e-4 + {O})', 'S': f'20 * ({O} > K)', 'D': '20 * E'}
    dcdt, start = {'O': 'F - R', 'E': 'S - D', 'F': '0 * F'}, {'O': 0.007, 'E': 0.0, 'F': supply}
    if O != 'O':
        rates.update(M=f'2e-4 * ({O} > K)', B='0.5 * Y')
        dcdt.update(X='(F - R) / x - y * M + y * B', Y='x * M - x * B')
        start.update(X=start.pop('O') / x, Y=0.0)
        del dcdt['O']
    model, _ = batch(rates, dcdt, start, steps=3, dt=1.0, constants={'k': 3e-3, 'K': 3e-3, 'x': x, 'y': y}, N=100)
    assert started
    total = model.profiles['O'] if O == 'O' else x * model.profiles['X'] + y * model.profiles['Y']
    np.testing.assert_allclose(total, 3e-3, atol=0.1 * unit(3e-3))
    np.testing.assert_allclose(model.profiles['E'], 8e-4 * 3.1 / 9e-3, atol=unit(0.28))


@pytest.mark.parametrize('dt', [1.0, 0.5])
def test_a_ramp_does_not_change_the_time_at_which_a_swing_passes(dt, started):
    # The swings of O are about one tolerance unit high. E tells when O passes: one unit of O is 100 units of E.
    F, constants = np.array([0.01925, 0.0195, 0.01975, 0.0205, 0.02075]), {'a': 0.11, 'h': 1.3e-3, 'K': 0.104}

    def exact(supply):  # from one pass to the next
        def threshold(t, y):
            return y[0] - constants['K']
        t, y, on, threshold.terminal = 0.0, [0.052, 0.0], False, True
        while t < 3.0:
            threshold.direction = -1 if on else 1
            part = solve_ivp(lambda t, y: [supply - constants['a'] * y[1] * y[0] / (constants['h'] + y[0]),
                                           7.0 * (on - y[1])],
                             (t, 3.0), y, events=threshold, method='Radau', rtol=1e-10, atol=1e-13)
            t, y, on = part.t[-1], part.y[:, -1], not on
        return y

    model, _ = batch({'R': 'a * E * O / (h + O)', 'S': '7 * (O > K)'}, {'O': 'F - R', 'E': 'S - 7 * E', 'F': '0 * F'},
                     {'O': 0.052, 'E': 0.0, 'F': F}, steps=round(3.0 / dt), dt=dt, constants=constants, N=5)
    assert started
    O, E = np.transpose([exact(supply) for supply in F])
    assert np.all(np.abs(model.profiles['O'] - O) < 0.15 * unit(O))
    assert np.all(np.abs(model.profiles['E'] - E) < 25 * unit(E))


@pytest.mark.parametrize('second, start', [('k * (N > 0.3)', 0.31), ('k * (O + N > K + 0.3)', 0.3),
                                           ('0.01 * (O + 0.01 * N > K + 0.00305)', 0.3)])  # looked at once
def test_evaluations_of_both_sides_are_counted(second, start, monkeypatch):
    seen, evaluate = {'rhs': 0, 'jac': 0}, reaction_ir.ReactionProgram.evaluate

    def spy(self, kernel, Y, C, nodes, *more):
        if kernel.__name__ in ('rhs', 'rhs_jac', 'rhs_jac_crossings'):
            seen['rhs'] += Y.shape[1]
            seen['jac'] += Y.shape[1] * (kernel.__name__ != 'rhs')
        return evaluate(self, kernel, Y, C, nodes, *more)

    monkeypatch.setattr(reaction_ir.ReactionProgram, 'evaluate', spy)
    _, stats = batch({'R1': 'k * (O > K)', 'R2': second}, {'O': 'a - R1', 'N': '2 * a - R2'},
                     {'O': 0.06, 'N': start}, steps=1)
    assert (stats[0].rhs_node_evals, stats[0].jac_node_evals) == (seen['rhs'], seen['jac'])


def test_the_last_step_of_a_node_with_ramps_is_counted(monkeypatch):
    # The first node ends its call while the second one goes on.
    seen, evaluate = {'rhs': 0, 'jac': 0}, reaction_ir.ReactionProgram.evaluate

    def spy(self, kernel, Y, C, nodes, *more):
        if kernel.__name__ not in ('arguments', 'values'):
            seen['rhs'] += Y.shape[1]
            seen['jac'] += Y.shape[1] * (kernel.__name__ != 'rhs')
        return evaluate(self, kernel, Y, C, nodes, *more)

    monkeypatch.setattr(reaction_ir.ReactionProgram, 'evaluate', spy)
    start = {f'X{i}': np.array([2.0, 4.0]) for i in range(4)}
    _, stats = batch({f'R{i}': f'2 * (X{i} > 2)' for i in range(4)},
                     {**{f'X{i}': f'1 - R{i}' for i in range(4)}, 'Z': '-rate * Z'}, {**start, 'Z': 1.0},
                     steps=1, dt=1.0, constants={'rate': np.array([1.0, 20.0])}, N=2)
    assert (stats[0].rhs_node_evals, stats[0].jac_node_evals) == (seen['rhs'], seen['jac'])


@pytest.mark.parametrize('policy', ['clip', 'raise'])
def test_a_threshold_next_to_zero_keeps_a_used_up_species(policy, started):
    # N can be used up before its ramp starts, because its threshold is only 0.03 units above zero.
    model, _ = batch({'R': '6 * O / (1e-4 + O) * (O > K)', 'U': '3 * where(N > 2.6e-8, (O > K), 0)'},
                     {'O': '0.2 - R', 'N': '0.04 - U', 'P': 'U'}, {'O': 0.2, 'N': 3e-4, 'P': 0.0}, steps=3, dt=0.2,
                     constants={'K': 0.1}, negative_policy=policy)
    assert started
    assert model.profiles['P'][0] == pytest.approx(0.0243, abs=unit(0.0243))


def test_jumps_that_do_not_balance_the_thresholds():
    # NumPy finds the first matrix singular, but its determinant is not zero.
    slope = 2.037671307445046
    pushes = np.array([[[-900.0, -2.0**-50], [900.0 * slope, 2.0**-50 * slope]], [[-12.0, -650.0], [0.58, 0.0]],
                       [[-1.0, 0.0], [1.0, 0.0]], [[-1.0, np.nan], [1.0, -1.0]]])
    speeds = np.array([[0.0, 2.0], [650.0, 0.0], [1.0, 1.0], [1.0, 1.0]])
    changes = _switches._balance(pushes, speeds[..., None])[..., 0]
    assert np.isnan(changes[[0, 2, 3]]).all()
    assert changes[1] == pytest.approx([0.0, 1.0])


def test_the_start_on_a_threshold_that_both_sides_leave(started):
    # X falls from the threshold at once. A ramp would keep it there for a while.
    model, _ = batch({'R': 'k * where(X >= K, 1, 0.05)', 'S': 'where(X >= K, 1, 0)'}, {'X': '0.2 - R', 'Q': 'S'},
                     {'X': 20.0, 'Q': 0.0}, steps=1, dt=1.0, constants={'K': 20.0})
    assert not started
    assert model.profiles['Q'][0] == pytest.approx(0.0, abs=unit(0.0))


@pytest.mark.parametrize('inflow, uptake, supply', [(10.0, 20.0, 0.1), (10.0, 200.0, 0.9), (10.0, 1000.0, 0.1),
                                                    (1.0, 210.0, 0.1)])
def test_a_threshold_that_holds_only_together_with_another_one(inflow, uptake, supply, started):
    # N falls to L while O is on K. The rates of N are equal on both sides of L: only the share at K changes them.
    model, _ = batch({'R': 'u * where((O > K) & (N >= L), 1, 0)', 'B': 'where(O > K, 0, 1)'},
                     {'O': 'a - R', 'N': 'f - B', 'P': 'R', 'Q': 'B'}, {'O': 0.5, 'N': 0.1, 'P': 0.0, 'Q': 0.0},
                     steps=3, dt=1.0, constants={'a': inflow, 'u': uptake, 'f': supply, 'L': 0.08, 'K': 0.4})
    y = [model.profiles[name][0] for name in 'ONPQ']
    assert started
    assert y == pytest.approx([0.4, 0.08, 3 * inflow + 0.1, 3 * supply + 0.02], abs=1e-3)


def test_the_other_ramp_keeps_its_share_at_the_start_of_a_ramp(monkeypatch):
    # The way to the threshold of X + Z moves X off its own one. The rates there must still be those that hold X.
    speeds, mix = [], _switches.Ramps._mix

    def spy(self, name, Y, C, nodes, forced=None, held=None):
        out = mix(self, name, Y, C, nodes, forced, held)
        if held is not None and self.any[nodes].any():
            speeds.append(np.abs(out[0][0][0]).max())
        return out

    monkeypatch.setattr(_switches.Ramps, '_mix', spy)
    model, _ = batch({'R': '3 * (X > K)', 'U': '2 * (X + Z > 1)'},
                     {'X': '1 - R + 0.2 * U', 'Z': '0.3 - U', 'P': 'U', 'Q': 'R'},
                     {'X': 0.5, 'Z': 0.49975, 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0, constants={'K': 0.5})
    assert speeds and max(speeds) < 0.7
    assert model.profiles['P'][0] == pytest.approx(0.29975, abs=unit(0.3))


# Q reads a second comparison near X > 1. The exact solution goes to and fro between the places directly below and above
# 1, so the second comparison has the share of the first one, no share, or all the time. From the given time on.
BESIDE = {
    'cubic': ('(X - 1)**3 > 0', 0.0), 'abs': ('(X - 1) * abs(X - 1) > 0', 0.0), 'square': ('X**2 > 1', 0.0),
    'steep far away': ('X - 1 + 1e15 * (X - 1)**3 > 0', 0.0), 'clock': ('(X - 1) * (1 + TIME) > 0', 0.0),
    'above': ('X > 1 + 1e-9', None), 'below': ('1 - (X > 1 - 1e-9)', None), 'quotient': ('X / Z > 1', 0.0),
    'both': ('(X**2 > 1) & ((X - 1)**3 > 0)', 0.0), 'one of two': ('(X**2 > 1) | ((X - 1)**3 > 0)', 0.0),
    'one hides the other': ('(X / Z > 1) * (log(X) > 0)', 0.0),
    'in a condition': ('where(X > 1, X**2 > 1, X > 2)', 0.0),
    'a used-up species': ('X + A > 1', 0.0), 'a large offset': ('log(X + 1000) > log(1001)', 0.0),
    'arrives': ('X > 1 + 0.2 * (abs(TIME - 0.5) - (TIME - 0.5))', 0.5),
    'arrives in the last step': ('X > 1 + 0.2 * (abs(TIME - 0.95) - (TIME - 0.95))', 0.95),
    'another comparison hides it': ('(X**2 > 1) * (TIME > 0.4)', 0.4),
    'equal on one side': ('(X - 1 - abs(X - 1)) == 0', 0.0), 'not equal': ('(X - 1 + abs(X - 1)) != 0', 0.0),
    'equal at the threshold': ('X == 1', None), 'equal comparisons': ('(X > 1) == (X > 0.5)', 0.0),
    'a jump in a side': ('X > 1 + where(TIME > 0.5, 0, 0.1)', 0.5), 'a product with a jump': ('(Z > 0.5) * X > 1', 0.0),
    'the jump of the ramp in a side': ('where(X > 1, X, 0) > 0.5', 0.0), 'a rate in a side': ('R > 0', 0.0),
}


@pytest.mark.parametrize('dt', [1.0, 0.5])
@pytest.mark.parametrize('name', BESIDE)
def test_a_second_comparison_next_to_a_ramp(name, dt, started):
    text, begin = BESIDE[name]
    model, stats = batch(
        {'R': 'k * (X > 1)', 'S': f'k * ({text})', 'U': 'k * (0.3 + 0.24 * cos(4 * TIME))'},
        {'X': 'U - R', 'Z': '0', 'A': '-A', 'P': 'R', 'Q': 'S'}, {'X': 1.0, 'Z': 1.0, 'A': 0.0, 'P': 0.0, 'Q': 0.0},
        steps=round(1 / dt), dt=dt, constants={'k': 5e-4})
    supply = [5e-4 * (0.3 * time + 0.06 * np.sin(4 * time)) for time in (begin or 0.0, 1.0)]
    assert started and sum(s.node_attempts for s in stats) < 200
    assert model.profiles['P'][0] == pytest.approx(supply[1], abs=unit(supply[1]))
    booked = 0.0 if begin is None else supply[1] - supply[0]
    assert model.profiles['Q'][0] == pytest.approx(booked, abs=2 * unit(booked))


@pytest.mark.parametrize('first', [True, False])
@pytest.mark.parametrize('threshold', [30.0, 1.0, 1e-6])
@pytest.mark.parametrize('text', ['X**2 > K**2', 'X**3 > K**3', 'log(X) > log(K)', 'X / (X + K) > 0.5',
                                  'exp(X / K) > exp(1)', 'X * X - K * X > 0'])
def test_a_threshold_in_another_function(text, threshold, first, started):
    # The state moves along a straight line, so it reaches the place beside a curved threshold only after some moves.
    rates = {'R': 'k * (X > K)', 'S': f'0.01 * ({text})'}
    model, _ = batch(rates if first else dict(reversed(rates.items())), {'X': '0.3 * k - R', 'P': 'R', 'Q': 'S'},
                     {'X': threshold, 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0, constants={'k': 5e-4, 'K': threshold})
    assert started
    assert model.profiles['P'][0] == pytest.approx(1.5e-4, abs=unit(1.5e-4))
    assert model.profiles['Q'][0] == pytest.approx(3e-3, abs=unit(3e-3))


@pytest.mark.parametrize('ends', [0.0, 1e-3])
def test_a_second_comparison_that_leaves_keeps_the_ramp(ends, started):
    # Y passes the second threshold fast, at the start or in the call. The wrong side counts for far less than one unit.
    model, stats = batch({'R': '5 * (X > 1)', 'S': f'(X + Y > 1 + {ends})'},
                         {'X': '2 - R', 'Y': '1', 'P': 'R', 'Q': 'S'}, {'X': 1.0, 'Y': 0.0, 'P': 0.0, 'Q': 1.0},
                         steps=1, dt=1.0)
    assert started and stats[0].node_attempts < 200
    assert model.profiles['Q'][0] == pytest.approx(2 - ends, abs=unit(2.0))


@pytest.mark.parametrize('uptake, supply, stock, end', [(5.0, 1.0, 0.235, 1.039303), (2.0, 0.5, 0.25, 1.0659205)])
def test_a_ramp_that_the_solution_leaves_inside_a_step(uptake, supply, stock, end, started):
    # The uptake uses up S. At 0.8 and at 0.6 it gets smaller than the supply, and X rises. End: LSODA from there on.
    model, _ = batch({'R': 'k * S / (h + S) * (X > 1)', 'U': 'S / (h + S) * (X > 1)'}, {'X': 'a - R', 'S': '-U'},
                     {'X': 1.0, 'S': stock}, steps=1, dt=1.0, constants={'k': uptake, 'a': supply, 'h': 0.3})
    assert started
    assert model.profiles['X'][0] == pytest.approx(end, abs=2 * unit(end))


# Two comparisons that change together, in different species or functions, or two ramps with a third comparison.
TOGETHER = {
    'two functions': (
        {'R': '0.01 * (X > 1)', 'S': '0.01 * (X**2 > 1)'}, {'X': '0.006 - R - S', 'P': 'R', 'Q': 'S'},
        {'X': 1.0, 'P': 0.0, 'Q': 0.0}, 1.0, {'P': 0.003, 'Q': 0.003}),
    # X + Y is constant, so both thresholds are one event.
    'two species that exchange one stock': (
        {'R': '0.001 * (X > 3)', 'S': '0.0015 * (Y < 7)'},
        {'X': '0.001 - R - S', 'Y': 'R + S - 0.001', 'P': 'R', 'Q': 'S'}, {'X': 3.0, 'Y': 7.0, 'P': 0.0, 'Q': 0.0}, 0.5,
        {'P': 4e-4, 'Q': 6e-4}),
    'round-off': (
        {'R': '0.0013 * (X > 7)', 'S': '0.0026 * (Y < 43)'},
        {'X': '7e-4 - R - S', 'Y': 'R + S - 7e-4', 'P': 'R', 'Q': 'S'}, {'X': 7.0, 'Y': 43.0, 'P': 0.0, 'Q': 0.0}, 1.0,
        {'P': 7e-4 / 3, 'Q': 14e-4 / 3}),
    'one of two independent ramps': (
        {'R': 'k * (X > 1)', 'V': 'k * (Y > 2)', 'S': 'k * (X**2 > 1) * (Y > 2)'},
        {'X': '0.999 * k - R', 'Y': '0.4 * k - V', 'P': 'R', 'Q': 'S'}, {'X': 1.0, 'Y': 2.0, 'P': 0.0, 'Q': 0.0}, 1.0,
        {'P': 4.995e-4, 'Q': 2e-4}),
    # The switch of X moves Y alone. Only both ramps together hold X.
    'two ramps that hold only together': (
        {'R': 'k * (X > 1)', 'V': 'k * (Y > 1)', 'S': 'k * ((X - 1)**3 > 0)'},
        {'X': '0.5 * k - V', 'Y': '0.29 * k + 0.6 * R - V', 'P': 'R', 'W': 'V', 'Q': 'S'},
        {'X': 1.0, 'Y': 1.0, 'P': 0.0, 'W': 0.0, 'Q': 0.0}, 0.2, {'P': 1.75e-4, 'W': 2.5e-4, 'Q': 1.75e-4}),
    # The steps start and end below a ramp that is as narrow as one atol. Only their stages are on it.
    'a narrow ramp': (
        {'R': '2.02e-4 * (X > K)', 'S': '6.7e-4 * where(X / (X + K) > 0.5, where(X**2 > K**2, 1, 0), 0)'},
        {'X': '3.9e-5 - R', 'Q': 'S'}, {'X': 0.192 - 4.5e-7, 'Q': 2.7e-5}, 1.0, {'Q': 1.5486e-4}),
}


@pytest.mark.parametrize('name', TOGETHER)
def test_comparisons_that_change_together(name, started):
    rates, dcdt, start, dt, exact = TOGETHER[name]
    model, stats = batch(rates, dcdt, start, steps=round(1 / dt), dt=dt, constants={'k': 5e-4, 'K': 0.192})
    assert started and sum(s.node_attempts for s in stats) < 300
    for species, value in exact.items():
        assert model.profiles[species][0] == pytest.approx(value, abs=2 * unit(value))


@pytest.mark.parametrize('text', ['(A > 2) > (A > 3)', '(A > 2) >= (A > 3)', '(A > 2) != (A > 3)', '(A > 2) > 0.5',
                                  '(A > 2) == 1', '1 <= (A > 2)', 'where(A > 2, X > 0, X < 0) > (A > 3)'])
def test_a_comparison_of_comparisons_next_to_a_ramp(text, started):
    model, _ = batch({'R': '5e-4 * (X > 1)', 'S': f'0.001 * ({text})'}, {'X': '2e-4 - R', 'P': 'R', 'Q': 'S'},
                     {'X': 1.0, 'A': 2.5, 'P': 0.0, 'Q': 0.0}, steps=2, dt=0.5)
    assert started
    assert [model.profiles[name][0] for name in 'XPQ'] == pytest.approx([1.0, 2e-4, 1e-3], abs=1e-6)


@pytest.mark.parametrize('off, share', [(0.0, 0.3), (1e-10, 0.3), (0.01, 0.0), (-0.01, 1.0)])
def test_a_comparison_of_the_implicit_ph_next_to_a_ramp(off, share, started):
    # Na goes up and down with O, so the pH passes ref where O passes K.
    def run(ref, steps=1, dt=1.0):
        model = Batch(1.0, dt, ode_method='batched_stiff', reaction_backend='numpy', ph_coupling='implicit',
                      streaming=True)
        for name, value in dict(O=K, DIC=3e-3, Na=2e-3, P=0.0, Q=0.0).items():
            model.add_species(name, init_conc=value)
        model.constants.update(k=5e-4, K=K, ref=ref)
        model.rates.update(U='0.3 * k', R='k * (O > K)', S='k * (pH > ref)')
        model.dcdt.update(O='U - R', Na='U - R', P='R', Q='S')
        model.add_acid(species=['CO2', 'HCO3', 'CO3'], pKa=[6.35, 10.33], total='DIC')
        model.add_ion(name='Na', charge=1, read_only=True)
        for _ in range(steps):
            model.step(dt)
        return model.profiles

    ref = run(0.0, dt=1e-12)['pH'][0]
    profiles = run(ref + off)
    assert started
    assert profiles['P'][0] == pytest.approx(1.5e-4, abs=unit(1.5e-4))
    assert profiles['Q'][0] == pytest.approx(5e-4 * share, abs=unit(5e-4))


def test_a_second_comparison_reads_what_a_fast_species_keeps(started):
    # A follows R at once: 1e4 * A == R. The offset of X in its ramp is no amount of A that a comparison may read.
    model, _ = batch({'R': 'k * (X > 1)', 'U': 'k * (0.4 + 0.24 * cos(4 * TIME))', 'S': 'k * (A > 1e-9)'},
                     {'X': 'U - R', 'A': 'R - 1e4 * A', 'P': 'R', 'Q': 'S'}, {'X': 1.0, 'A': 2e-8, 'P': 0.0, 'Q': 0.0},
                     steps=1, dt=1.0, constants={'k': 5e-4})
    assert started
    assert model.profiles['Q'][0] == pytest.approx(5e-4, abs=unit(5e-4))


SWINGS = 'k * (0.3 + 0.24 * cos(4 * TIME))'  # this supply moves the solution to and fro in its ramp
BOOKED = 5e-4 * (0.3 + 0.06 * np.sin(4.0))  # its integral over one unit of time for k = 5e-4


@pytest.mark.parametrize('sink', [0.0, 1e4])
def test_a_species_that_the_ramped_rate_makes_is_there(sink, started):
    model, _ = batch({'R': 'k * (X > 1)', 'U': SWINGS, 'S': 'k * (A > 0)'}, {'X': 'U - R', 'A': 'R - v * A', 'Q': 'S'},
                     {'X': 1.0, 'A': 0.0, 'Q': 0.0}, steps=1, dt=1.0, constants={'k': 5e-4, 'v': sink})
    assert started
    assert model.profiles['Q'][0] == pytest.approx(5e-4, abs=unit(5e-4))


@pytest.mark.parametrize('level, rest, time', [(3e8, 0.03, 1.0), (3e6, 0.002, np.log(28 / 3) / 200)])
def test_a_place_does_not_use_up_a_small_stock(level, rest, time, started):
    # The place beside 3e8 is 0.03 away, as much as there is of Y. But Y stays above 0.029. In the second case, it is
    # only 0.0003 away, and Y comes to 0.005 at a known time.
    model, _ = batch({'R': 'k * (X > K)', 'S': '(Y > 0.005)'},
                     {'X': '0.5 * k - R', 'Y': '200 * (rest - Y) + 0.5 * k - R', 'Q': 'S'},
                     {'X': level, 'Y': 0.03, 'Q': 0.0}, steps=1, dt=1.0, constants={'K': level, 'k': 0.2, 'rest': rest})
    assert started
    assert model.profiles['Q'][0] == pytest.approx(time, abs=2 * unit(time))


@pytest.mark.parametrize('ramp, beside, threshold', [
    ('X > K', 'X * Z > K', 2e-8), ('X**2 > K**2', 'X > K', 1.0), ('X**2 > K**2', 'X > K', 1e-6),
    ('X / (X + K) > 0.5', 'log(X) > log(K)', 1.0), ('log(X) > log(K)', 'X**3 > K**3', 30.0)])
def test_the_place_beside_a_ramp_at_zero_or_with_a_curved_threshold(ramp, beside, threshold, started):
    model, stats = batch(
        {'R': f'k * ({ramp})', 'U': SWINGS, 'S': f'k * ({beside})'}, {'X': 'U - R', 'Z': '0', 'P': 'R', 'Q': 'S'},
        {'X': threshold + 1e-5, 'Z': 1.0, 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0, constants={'k': 5e-4, 'K': threshold})
    assert started and stats[0].node_attempts < 100
    assert [model.profiles[name][0] for name in 'PQ'] == pytest.approx([BOOKED + 1e-5] * 2, abs=unit(BOOKED))


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2])
@pytest.mark.parametrize('k, a, b, low, high', [
    (8.673515e-4, 1.375821, -0.6586932, 6.173185, 6.191707),
    (3.207382e-2, 1.302044, -0.6140364, 0.01092414, 0.01095991)])
def test_two_thresholds_of_one_species_hold_in_turn(k, a, b, low, high, dt, started):
    # X rests at L until the supply is less than k. Then it falls, and it can rest at K.
    model, _ = batch({'R': 'k * (X > K)', 'S': 'k * (X > L)'}, {'X': 'k * (a + b * TIME) - R - S', 'P': 'R', 'Q': 'S'},
                     {'X': high, 'P': 0.0, 'Q': 0.0}, steps=round(1 / dt), dt=dt,
                     constants={'k': k, 'a': a, 'b': b, 'K': low, 'L': high})
    leaves = (1 - a) / b
    above = k * (a - 1 + 0.5 * b * leaves) * leaves  # what S takes until then
    assert started
    assert model.profiles['Q'][0] == pytest.approx(above, abs=2 * unit(above))
    assert model.profiles['X'][0] == pytest.approx(max(low, high + 0.5 * k * b * (1 - leaves)**2), abs=0.5 * unit(high))


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2, 0.1])
def test_two_ramps_start_with_the_shares_that_hold_together(dt, started):
    # Y > 2 feeds X, and only X > 1 with Y > 2 uses up Y. Each start of a ramp is a new guess of both shares, and a
    # wrong guess moves the solution in each call.
    model, stats = batch({'R': '2 * (X > 1)', 'S': '2.5 * (Y > 2)', 'U': '0.7 * (X > 1) * (Y > 2)'},
                         {'X': '0.3 - R + S', 'Y': '0.1 - U', 'P': 'R', 'Q': 'S'},
                         {'X': 1.0, 'Y': 2.0, 'P': 0.0, 'Q': 0.0}, steps=round(1 / dt), dt=dt)
    second = (np.sqrt(0.15**2 + 5 / 7) - 0.15) / 2.5
    assert started and max(s.node_attempts for s in stats) < 100
    assert model.profiles['P'][0] == pytest.approx(0.3 + 2.5 * second, abs=3 * unit(1.0))
    assert model.profiles['Q'][0] == pytest.approx(2.5 * second, abs=3 * unit(0.7))
    assert model.profiles['X'][0] == pytest.approx(1.0, abs=unit(1.0))
    assert model.profiles['Y'][0] == pytest.approx(2.0, abs=unit(2.0))


@pytest.mark.parametrize('dt', [1.0, 0.2])
def test_the_place_beside_a_ramp_that_does_not_hold_yet(dt, started):
    # Z > L feeds X, and only X > K uses up Z. Until the shares fit, the jump of the ramp at L does not lead to L. The
    # place beside L along this jump is far away, on the other side of K.
    model, _ = batch({'R': '2 * (X > K)', 'S': '3.7 * (Z > L)', 'U': '1.7 * where(Z > L, (X > K), 0.05)'},
                     {'X': '0.017 - R + S', 'Z': '0.8 - U', 'P': 'R', 'Q': 'S'},
                     {'X': 2.85, 'Z': 0.0127, 'P': 0.0, 'Q': 0.0}, steps=round(2 / dt), dt=dt,
                     constants={'K': 2.85, 'L': 0.0127})
    second = (0.0415 + np.sqrt(0.0415**2 + 7.4 * (0.8 / 1.7 - 0.05))) / 3.7
    assert started
    assert model.profiles['P'][0] == pytest.approx(0.034 + 7.4 * second, abs=unit(3.6))
    assert model.profiles['Q'][0] == pytest.approx(7.4 * second, abs=unit(3.6))


@pytest.mark.parametrize('stock, second', [(785.0, 0.0033), (785.0, 0.004), (790.0, 0.004)])
def test_a_solution_that_comes_to_its_ramp_in_long_steps(stock, second, started):
    # One step takes X through its ramp many times before a step ends on it. Until then no other species moves with X:
    # Z has a threshold a factor of three below its value, and it follows its rates at once.
    model, stats = batch(
        {'R': '119 * (X > 400)', 'S': '0.08 * (Y > 0.01) * (Z > 2e-8)', 'T': '170 * Z / (4e-6 + Z)',
         'U': '0.1 * (X > 400)'}, {'X': '7 - R', 'Y': '0.016 - S', 'Z': '2.3 - T - 0.5 * U', 'P': 'R', 'Q': 'S'},
        {'X': stock, 'Y': second, 'Z': 1e-3, 'P': 0.0, 'Q': 0.0}, steps=1, dt=5.0)
    assert started and stats[0].node_attempts < 250
    assert model.profiles['P'][0] == pytest.approx(stock - 365, abs=0.1 * unit(stock))
    assert model.profiles['Q'][0] == pytest.approx(second + 0.07, abs=0.1 * unit(0.07))


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2])
def test_a_place_does_not_use_up_a_fast_species(dt, started):
    # Y rests a factor of 100 above L, and a move along the jump of X alone would take all of it.
    model, stats = batch(
        {'R': 'where(Y > L, 1, 0.5) * 0.12 * (X >= K)', 'T': '73 * Y / (3e-5 + Y) * where(Y > L, (X >= K), 0.05)',
         'S': '3 * (Y <= L)'}, {'X': '0.09 - R', 'Y': '0.47 - T', 'P': 'S', 'Q': 'R'},
        {'X': 0.517, 'Y': 0.0, 'P': 0.0, 'Q': 0.0}, steps=round(1 / dt), dt=dt, constants={'K': 0.507, 'L': 2e-9})
    assert started and sum(s.node_attempts for s in stats) < 300
    assert model.profiles['P'][0] < 1e-6
    assert model.profiles['Q'][0] == pytest.approx(0.1, abs=unit(0.1))


def test_a_second_ramp_starts_with_the_share_that_the_first_one_has_on_each_side(started):
    # R ends where Y passes its threshold, so the ramp of X holds only below it. With the same share of X on both sides,
    # the second threshold does not look like one that can hold.
    model, _ = batch({'R': '99 * (X > 0.002375) * (Y < 0.728 * X + 0.149)', 'S': '7 * (Y > 0.728 * X + 0.149)'},
                     {'X': '5 - R', 'Y': '0.5 - S', 'P': 'R', 'Q': 'S'}, {'X': 0.005, 'Y': 0.13, 'P': 0.0, 'Q': 0.0},
                     steps=1, dt=1.0)
    level = 0.728 * 0.002375 + 0.149
    assert started
    assert model.profiles['X'][0] == pytest.approx(0.002375, abs=0.1 * unit(0.002375))
    assert model.profiles['P'][0] == pytest.approx(5.002625, abs=0.1 * unit(5.0))
    assert model.profiles['Y'][0] == pytest.approx(level, abs=0.1 * unit(level))
    assert model.profiles['Q'][0] == pytest.approx(0.63 - level, abs=0.1 * unit(0.5))


@pytest.mark.parametrize('dt, policy', [(3.0, 'raise'), (1.5, 'clip'), (1.0, 'clip')])
def test_a_fast_species_that_rests_beside_its_threshold(dt, policy, started):
    # X falls to its rest at 2.5e-7. That is a quarter of its tolerance unit, but it is above L, so T stays off. A ramp
    # at L starts on the way, and between L and the rest the reaction of X slows down as fast as the ramp mixes.
    model, _ = batch(
        {'R': '12.3 * X / (1e-6 + X) * where(X > L, (Y > 21), 0.05)', 'S': '12 * (Y > 21)', 'T': '0.14 * (X <= L)'},
        {'X': '0.9 - R', 'Y': '4.4 - S', 'P': 'T', 'Q': 'S'}, {'X': 0.0, 'Y': 20.8, 'P': 0.0, 'Q': 0.0},
        steps=round(3 / dt), dt=dt, constants={'L': 4e-8}, negative_policy=policy)
    assert 0 < len(started) < 20  # a ramp that does not hold does not start again and again
    assert model.profiles['P'][0] < 1e-6
    assert model.profiles['Q'][0] == pytest.approx(13.0, abs=0.1 * unit(13.0))


@pytest.mark.parametrize('dt, stock, supply, uptake, below, inflow, loss, threshold', [
    (1.5, 0.1, 1.7, 18.0, 0.51, 3.1, 8.6, 4.5e-7), (1.0, 0.1, 1.7, 18.0, 0.51, 3.1, 8.6, 4.5e-7),  # not stable at L
    (1.0, 0.1, 1.0, 18.0, 0.46, 3.9, 8.5, 1.6e-7),  # the same with a jump that is much smaller than that of Y
    (1.5, 0.1, 0.69, 19.0, 0.25, 5.6, 18.0, 3.4e-7),  # stable, but both sides of L lead down
])
def test_a_fast_species_that_rests_below_a_threshold_it_has_passed(
        dt, stock, supply, uptake, below, inflow, loss, threshold, started):
    # X falls through L to its rest, which is nearer to L than its tolerance unit.
    model, _ = batch(
        {'R': 'v * X / (1e-6 + X) * where(X > L, (Y > 21), f)', 'S': 'u * (Y > 21)', 'T': '0.28 * (X > L)'},
        {'X': 'a - R', 'Y': 'b - S', 'P': 'T', 'Q': 'S'}, {'X': stock, 'Y': 21.0, 'P': 0.0, 'Q': 0.0},
        steps=round(3 / dt), dt=dt,
        constants={'a': supply, 'v': uptake, 'f': below, 'b': inflow, 'u': loss, 'L': threshold})
    assert started
    assert model.profiles['P'][0] == pytest.approx(0.28 * stock / (uptake * inflow / loss - supply), abs=1e-5)
    assert model.profiles['Q'][0] == pytest.approx(3 * inflow, abs=0.1 * unit(3 * inflow))


def test_a_fast_species_that_comes_to_rest_on_its_threshold(started):
    # X falls to L and stays there, while Y stands on its own threshold. X is so fast that a step misses a narrow ramp.
    model, _ = batch(
        {'R': '17 * X / (1e-6 + X) * where(X > L, (Y > 21), 0.48)', 'S': '10 * (Y > 21)', 'T': '0.1 * (X <= L)'},
        {'X': '1.2 - R', 'Y': '4.8 - S', 'P': 'T', 'Q': 'S'}, {'X': 1.0, 'Y': 20.0, 'P': 0.0, 'Q': 0.0},
        steps=10, dt=0.3, constants={'L': 5.2e-7})
    time = 1 / 4.8 + (1 + 1.2 / 4.8) / (17 * 0.48 - 1.2)
    assert started
    assert model.profiles['P'][0] == pytest.approx(0.1 * (3 - time), abs=0.1 * unit(0.26))
    assert model.profiles['Q'][0] == pytest.approx(13.4, abs=0.1 * unit(13.4))


@pytest.mark.parametrize('threshold, level, slope, supply, inflow, uptake, loss', [
    (0.02, 0.05, 0.7, 3.0, 0.4, 40.0, 4.0), (0.005, 0.1, 1.5, 5.0, 0.5, 60.0, 5.0)])
def test_many_calls_do_not_add_up_their_starts(threshold, level, slope, supply, inflow, uptake, loss, started):
    # X and Y stay at their thresholds. Each call starts a little beside them, where the one before it ended.
    model, _ = batch(
        {'R': 'k * (X > K) * (Y <= b * X + L)', 'S': 'm * (Y > b * X + L)', 'T': '(X > K)'},
        {'X': 'F - R', 'Y': 'G - S', 'Q': 'T'},
        {'X': threshold, 'Y': slope * threshold + level, 'Q': 0.0}, steps=30, dt=0.1,
        constants={'K': threshold, 'L': level, 'b': slope, 'F': supply, 'G': inflow, 'k': uptake, 'm': loss})
    time = 3 * supply / (uptake * (1 - inflow / loss))
    assert started
    assert model.profiles['Q'][0] == pytest.approx(time, abs=0.1 * unit(time))


def test_two_ramps_of_very_different_widths_hold_the_solution(started):
    # X falls fast only below the threshold of Y, and Y falls only above that of X. Both stay at their thresholds. If X
    # falls below its threshold by a tenth of a tolerance unit, Y rises by hundreds of them. Rounding can do this in
    # single cells.
    model, _ = batch(
        {'R': '89.6 * where(X >= K, Y <= L, 0.05)', 'S': '6.46 * Y / (1e-4 + Y) * where(Y >= L, X > K, 0.05)'},
        {'X': '4.54 - R', 'Y': '0.449 - S', 'P': 'R', 'Q': 'S'},
        {'X': 126 + 0.0126 * np.linspace(-0.5, 0.5, 24), 'Y': 0.0541, 'P': 0.0, 'Q': 0.0}, steps=30, dt=0.1,
        constants={'K': 126.0, 'L': 0.0541}, N=24)
    assert started
    assert np.all(np.abs(model.profiles['X'] - 126) < unit(126.0))
    assert np.sum(np.abs(model.profiles['Y'] - 0.0541) < unit(0.0541)) >= 20


@pytest.mark.parametrize('dt', [1.0, 0.1])
@pytest.mark.parametrize('stock', [0.0, 5.9e-8, 1e-7])
def test_a_threshold_far_below_the_tolerance(stock, dt, started):
    # The rates depend on X, which is less than a tolerance unit: X must stay at 6e-8, not only near it.
    model, _ = batch({'R': '2 * X / (1.6e-6 + X) * (X > 6e-8)', 'T': '(X > 6e-8)'},
                     {'X': '0.05 - R', 'P': 'R', 'Q': 'T'}, {'X': stock, 'P': 0.0, 'Q': 0.0},
                     steps=round(2 / dt), dt=dt)
    time = 2 * 0.05 * (1.6e-6 + 6e-8) / (2 * 6e-8)
    assert started
    assert model.profiles['P'][0] == pytest.approx(0.1, abs=0.1 * unit(0.1))
    assert model.profiles['Q'][0] == pytest.approx(time, abs=0.1 * unit(time))


@pytest.mark.parametrize('stock', [0.2432, 0.243])
@pytest.mark.parametrize('dt', [1.0, 0.5])
def test_a_ramp_waits_for_another_one_and_stays(stock, dt, started):
    # Y comes to its threshold first and stays there. X falls to its own one in 0.0002 days, or starts on it.
    model, _ = batch({'R': '(X > 0.243)', 'S': '100 * Y / (5e-6 + Y) * (Y > 2e-7)', 'T': '4 * (Y > 2e-7)'},
                     {'X': '0.03 - R', 'Y': '0.6 - S', 'P': 'T', 'Q': 'S'},
                     {'X': stock, 'Y': 0.001, 'P': 0.0, 'Q': 0.0}, steps=round(1 / dt), dt=dt)
    y = {name: values[0] for name, values in model.profiles.items()}
    assert started
    assert y['X'] == pytest.approx(0.243, abs=0.1 * unit(0.243))
    assert y['P'] == pytest.approx(4 * 0.6 / (100 * 0.2 / 5.2), abs=0.5 * unit(0.624))
    assert y['Q'] == pytest.approx(0.601, abs=0.1 * unit(0.601))


@pytest.mark.parametrize('dt', [1.0, 0.5])
@pytest.mark.parametrize('fast, slow', [(0.0, 0.0009), (1e-7, 0.001), (1e-6, 0.0)])
def test_a_fast_species_that_gives_back_what_a_jump_gives_it(fast, slow, dt, started):
    # Above the threshold X gains 1 and Y loses 0.08, but X, with a time of 4e-7 days, keeps nothing of its gain.
    model, _ = batch({'R': '900 * X / (4e-4 + X)', 'S': '0.08 * (X + Y >= 0.001)', 'T': '2 * (X + Y >= 0.001)'},
                     {'X': '0.5 * T - R', 'Y': '0.05 - S', 'P': 'S', 'Q': 'T'},
                     {'X': fast, 'Y': slow, 'P': 0.0, 'Q': 0.0}, steps=round(1 / dt), dt=dt)
    time = 1 - (0.001 - slow) / 0.05  # on the threshold, with a share of 0.05 / 0.08
    assert started
    assert model.profiles['P'][0] == pytest.approx(0.05 * time, abs=0.1 * unit(0.05))
    assert model.profiles['Q'][0] == pytest.approx(1.25 * time, abs=0.1 * unit(1.25))


@pytest.mark.parametrize('steps, r, s, x, y, low, high', [
    (1, 0.8, 2.0, 0.03, 0.2, 0.001, 0.1), (3, 0.8, 2.0, 0.03, 0.2, 0.001, 0.1),
    (11, 0.49473, 2.4378, 0.033978, 0.18712, 0.0040582, 0.074101)])
def test_a_start_on_two_thresholds_that_hold_each_other(steps, r, s, x, y, low, high, started):
    # X moves the ramp of Y, and Y moves that of X: a share of 0.5 for each would leave the point for a long way.
    model, stats = batch({'R': 'r * (Y <= high)', 'S': 's * (X >= low)'},
                         {'X': 'x - R', 'Y': 'y - S', 'P': 'R', 'Q': 'S'},
                         {'X': low, 'Y': high, 'P': 0.0, 'Q': 0.0}, steps=steps, dt=3 / steps,
                         constants={'r': r, 's': s, 'x': x, 'y': y, 'low': low, 'high': high})
    expected = {'X': low, 'Y': high, 'P': 3 * x, 'Q': 3 * y}
    assert started
    assert {name: model.profiles[name][0] for name in expected} == pytest.approx(expected, rel=1e-6)
    assert sum(s.node_attempts for s in stats) < 150 + 50 * steps


@pytest.mark.parametrize('dt', [0.5, 0.2])
def test_a_threshold_that_another_species_passes_at_the_same_time(dt, started):
    # X + Y stays 2. Beside the ramp of X too, the state must go to its threshold along the jump, which moves Y as well.
    model, _ = batch({'R': '0.08 * (X > 1)', 'S': '0.12 * (Y < 1)'},
                     {'X': '0.02 - R - S', 'Y': 'R + S - 0.02', 'P': 'R', 'Q': 'S'},
                     {'X': 0.9995, 'Y': 1.0005, 'P': 0.0, 'Q': 0.0}, steps=round(1 / dt), dt=dt)
    expected = {'X': 1.0, 'Y': 1.0, 'P': 0.0078, 'Q': 0.0117}  # on the thresholds for 0.975 days, with 0.1 of each
    assert started
    assert {name: model.profiles[name][0] for name in expected} == pytest.approx(expected, rel=1e-4)


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2])
@pytest.mark.parametrize('level', [1e-7, 1e-6, 1e-5])
def test_a_small_threshold_that_another_species_passes_at_the_same_time(level, dt, started):
    # X + Y stays 1 + K. X is at most twice its threshold K, and the jump still moves X and Y together.
    below = level * np.linspace(0.05, 1.0, 20)
    model, _ = batch({'R': '0.3 * (X > K)', 'S': '0.08 * (Y < 1)'},
                     {'X': '0.03 - R - S', 'Y': 'R + S - 0.03', 'P': 'R', 'Q': 'S'},
                     {'X': level - below, 'Y': 1 + below, 'P': 0.0, 'Q': 0.0}, steps=round(1 / dt), dt=dt, N=20,
                     constants={'K': level})
    time = (1 - below / 0.03) * 0.03 / 0.38  # with both rates
    assert started
    np.testing.assert_allclose(model.profiles['X'], level, rtol=0, atol=unit(level))
    np.testing.assert_allclose(model.profiles['P'], 0.3 * time, rtol=0, atol=unit(0.02))
    np.testing.assert_allclose(model.profiles['Q'], 0.08 * time, rtol=0, atol=unit(0.006))


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2])
@pytest.mark.parametrize('rates, rest, level', [
    ({'R': '0.12 * where(Y > L, 1, 0.5) * (X > K)', 'T': '73 * Y / (1e-5 + Y) * where(Y > L, X > K, 0.05)',
      'V': '0.47', 'S': '3 * (Y <= L)'}, 1e-5 * 0.47 / (0.75 * 73 - 0.47), 1e-8),
    ({'R': '0.12 * where(Y < L, 1, 0.5) * (X > K)', 'T': '44 * Y / (4e-6 + Y)', 'V': '0.47 * where(Y < L, X > K, 0.05)',
      'S': '3 * (Y >= L)'}, 4e-6 * 0.3525 / (44 - 0.3525), 2e-7)])
def test_a_ramp_does_not_move_a_small_species_through_its_threshold(rates, rest, level, dt, monkeypatch, started):
    # Y rests far below its tolerance, next to L. One unit of X on the way to K is hundreds of units of Y. And if Y is
    # nearly used up, its place beside K is still above zero.
    places, lowest = _switches.Ramps._places, []

    def spy(self, Y, *args):
        less = Y.copy()
        less[1] = 1e-9 * np.abs(Y[1]) + 1e-30
        lowest.append(np.min(places(self, less, *args)[1]))
        return places(self, Y, *args)

    monkeypatch.setattr(_switches.Ramps, '_places', spy)
    above = np.linspace(0.001, 0.029, 60)
    model, stats = batch(rates, {'X': '0.09 - R', 'Y': 'V - T', 'P': 'S', 'Q': 'R'},
                         {'X': 0.507 + above, 'Y': rest, 'P': 0.0, 'Q': 0.0}, steps=round(1 / dt), dt=dt, N=60,
                         constants={'K': 0.507, 'L': level})
    assert started and min(lowest) > 0.0
    assert sum(s.node_attempts for s in stats) < 200 * 60
    np.testing.assert_allclose(model.profiles['Y'], rest, rtol=1e-2)
    np.testing.assert_allclose(model.profiles['P'], 0.0, atol=1e-6)
    np.testing.assert_allclose(model.profiles['Q'], 0.09 + above, rtol=0, atol=unit(0.1))


def test_three_ramps_of_different_speed(started):
    # The motion on one ramp can grow for a while. The other two must still hold the solution.
    X = np.linspace(0.225, 0.24, 10)
    model, stats = batch({'R': '2.655 * (X >= 0.2133)', 'S': '0.342 * (X + Y > 0.256)',
                          'T': '32.5 * (Z > 0.0751) * (X + Y > 0.256)'},
                         {'X': '0.1645 - R', 'Y': '0.0422 - S', 'Z': '0.7737 - T', 'P': 'R', 'Q': 'S', 'W': 'T'},
                         {'X': X, 'Y': 0.1, 'Z': 0.08, 'P': 0.0, 'Q': 0.0, 'W': 0.0}, steps=6, dt=0.5, N=10)
    assert started
    assert sum(s.node_attempts for s in stats) < 470 * 10
    np.testing.assert_allclose(model.profiles['P'], X + 0.1645 * 3 - 0.2133, rtol=2e-3)
    np.testing.assert_allclose(model.profiles['Q'], 0.1 + 0.0422 * 3 - 0.0427, rtol=2e-3)
    np.testing.assert_allclose(model.profiles['W'], 0.08 + 0.7737 * 3 - 0.0751, rtol=2e-3)


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2])
@pytest.mark.parametrize('K, F, a, c, k, h, level', [
    (0.1047, 0.09483, 0.24146, 0.23107, 4.4161, 1.5417e-5, 5.541e-6),
    (0.5765, 0.08158, 0.6287, 0.5816, 4.177, 1.176e-5, 5.075e-6),
    (1.944, 0.2054, 0.9312, 0.6855, 13.84, 2.635e-5, 7.405e-6)])
def test_a_threshold_that_reads_a_fast_species(K, F, a, c, k, h, level, dt, started):
    # Most of what X loses above the threshold goes to Z, and Z is used up at once. So Z is not what moves the sum.
    off = K * np.linspace(-0.01, 0.01, 20)
    model, stats = batch({'R': 'a * (X + Z > K)', 'V': 'c * (X + Z > K)', 'T': 'k * Z / (h + Z)', 'S': '0.9 * (Z > L)'},
                         {'X': 'F - R - S', 'Z': 'V - T', 'P': 'S', 'Q': 'R'},
                         {'X': K + off, 'Z': 0.0, 'P': 0.0, 'Q': 0.0}, steps=round(1 / dt), dt=dt, N=20,
                         constants={'K': K, 'F': F, 'a': a, 'c': c, 'k': k, 'h': h, 'L': level})
    rest = h * c * F / (k * a - c * F)
    assert started
    assert sum(s.node_attempts for s in stats) < (100 + 100 / dt) * 20
    np.testing.assert_allclose(model.profiles['X'] + model.profiles['Z'], K, rtol=0, atol=unit(K))
    np.testing.assert_allclose(model.profiles['Z'], rest, rtol=0, atol=2 * unit(rest))
    np.testing.assert_allclose(model.profiles['P'], 0.0, atol=1e-6)
    np.testing.assert_allclose(model.profiles['Q'], F + off, rtol=0, atol=2 * unit(F))


@pytest.mark.parametrize('dt', [1.0, 0.5])
def test_a_ramp_that_comes_back_after_its_jump_was_away(dt, started):
    # Below the threshold of X, that of Y has no jump, and no state reaches a threshold along a jump that is zero.
    stock = np.linspace(0.11, 0.2, 20)
    model, _ = batch({'R': '3 * (X > 0.1)', 'S': '50 * where(Y > 0.5 * X + 0.1, X > 0.1, 0)'},
                     {'X': '2 - R', 'Y': '2 - S', 'P': 'R', 'Q': 'S'},
                     {'X': stock, 'Y': 0.149, 'P': 0.0, 'Q': 0.0}, steps=round(1 / dt), dt=dt, N=20)
    assert started
    assert model.profiles['P'] == pytest.approx(stock + 1.9, rel=1e-4)
    assert model.profiles['Q'] == pytest.approx(np.full(20, 1.999), rel=1e-4)


def test_a_ramp_that_does_not_hold_yet_takes_the_short_way(started):
    # X has a time of 1e-5 days. In shorter steps, the ramp of X + Y does not hold it, and the jump leads away from it.
    stock = 2.9 * (1 + 1e-12 * np.arange(10))
    model, _ = batch({'R': '8 * X / (1e-4 + X) * (X > 4e-7)', 'S': '0.4 * (X + Y > 2.9)', 'T': '0.5 * (X + Y > 2.9)'},
                     {'X': '0.04 - R + T', 'Y': '0.04 - S', 'P': 'S', 'Q': 'T'},
                     {'X': 9e-4, 'Y': stock, 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0, N=10, negative_policy='raise')
    rest = 1e-4 * 0.09 / 7.91  # of X, with a share of 0.1
    assert started
    assert model.profiles['X'] == pytest.approx(np.full(10, rest), abs=1e-6)
    assert model.profiles['P'] == pytest.approx(stock + 0.04 - 2.9 + rest, abs=1e-4)


@pytest.mark.parametrize('dt', [1.0, 0.2])
def test_a_solution_that_leaves_two_ramps_and_comes_back_to_one(dt, started):
    # X stays on its threshold until U is 0.045, Y on 0.2 X + 0.1 until U is 0.25. Then Y is above it for a short time,
    # and U falls until the threshold comes back. With as few rejections as without ramps, the end of this time is lost.
    model, _ = batch(
        {'R': '200 * U * (X >= 0.02)', 'S': '0.2 * U * (Y > 0.2 * X + 0.1)', 'T': '8 * (Y > 0.2 * X + 0.1)'},
        {'X': '9 - R', 'Y': '0.05 - S', 'U': '-T'}, {'X': 0.0, 'Y': 0.1, 'U': 0.4}, steps=round(1 / dt), dt=dt)
    above = 0.8 * 0.025625**2  # Y - 0.2 X - 0.1 where X leaves
    time = (0.041 + np.sqrt(0.041**2 + 4 * 159.2 * above)) / 318.4  # from there to the threshold
    rest, stock = 0.045 - 8 * time, 0.02 + 800 * time**2
    assert started
    assert model.profiles['U'][0] == pytest.approx(rest, abs=2 * unit(rest))
    assert model.profiles['X'][0] == pytest.approx(stock + (9 - 200 * rest) * (0.87 - time), abs=3 * unit(2.7))


@pytest.mark.parametrize('dt', [1.0, 0.5])
def test_a_threshold_that_comes_to_a_ramp_takes_the_solution_over(dt, started):
    # Both ramps move only X, so only one of them can hold it. The threshold of S falls to that of R and passes it.
    model, _ = batch({'R': '4 * (X > 1)', 'S': '1.5 * (X > 1.02 - 0.03 * TIME)'},
                     {'X': '1 - R - S', 'P': 'R', 'Q': 'S'}, {'X': 1.0, 'P': 0.0, 'Q': 0.0}, steps=round(1 / dt), dt=dt)
    assert started
    assert model.profiles['X'][0] == pytest.approx(0.99, abs=0.1 * unit(1.0))
    assert model.profiles['P'][0] == pytest.approx(2 / 3, abs=2 * unit(1.0))
    assert model.profiles['Q'][0] == pytest.approx(1.03 / 3, abs=2 * unit(1.0))


def test_the_return_to_the_start_looks_at_the_start():
    # S leaves X > 1 at 0.75. Then Y gets its ramp, and the node goes back to the start, where S is at X > 1 again.
    model, _ = batch({'R': 'k * (X > 1)', 'S': 'k * (X > 1 + (abs(W - 0.75) + (W - 0.75)))', 'T': '0.002 * (Y > 1)'},
                     {'X': '0.5 * k - R', 'W': '1', 'Y': '(0.03 + 0.9 * W) * 0.002 - T', 'P': 'R', 'Q': 'S'},
                     {'X': 1.0, 'W': 0.0, 'Y': 1.0, 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0, constants={'k': 4e-4})
    assert model.profiles['Q'][0] == pytest.approx(1.5e-4, abs=unit(1.5e-4))


def test_a_ramp_follows_only_the_ends_of_accepted_steps(monkeypatch):
    # Not a rejected trial, and not the shifted state with which the end test looks at a used-up species.
    used, checked, states = {'_follow': []}, [], {}
    ends, advance = _switches.Ramps.ends, rosenbrock._Integration._advance

    def spy(name, nodes, method):
        def wrapper(self, *args):
            used[name].extend(nodes(*args).tolist())
            return method(self, *args)
        monkeypatch.setattr(_switches.Ramps, name, wrapper)

    def see(self, nodes, middle, seen, more, *at_the_end):
        before = self.above[:, nodes[~more]].copy()
        ends(self, nodes, middle, seen, more, *at_the_end)
        assert np.array_equal(self.above[:, nodes[~more]], before)
        if seen[1] is not None:
            states.update(zip(nodes.tolist(), seen[1].state.T))

    def compare(self, nodes, step, trial, factor, accept, *more):
        for k, node in enumerate(nodes.tolist()):
            for name in used:
                if states and node in used[name]:
                    checked.append((name, bool(accept[k]) and np.array_equal(trial[:, k], states[node])))
        for record in (*used.values(), states):
            record.clear()
        return advance(self, nodes, step, trial, factor, accept, *more)

    spy('_follow', lambda nodes, *more: nodes, _switches.Ramps._follow)
    monkeypatch.setattr(_switches.Ramps, 'ends', see)
    monkeypatch.setattr(rosenbrock._Integration, '_advance', compare)
    batch({'R': 'k * E * O / (1e-4 + O) + 1e-4 * (O > K)', 'S': '20 * (O > K)', 'D': '20 * E', 'V': '(O > 2 * K)'},
          {'O': 'a - R', 'E': 'S - D', 'P': 'R', 'Q': 'V'},
          {'O': np.linspace(1e-3, 8e-3, 12), 'E': 0.0, 'P': 0.0, 'Q': 0.0}, steps=3, dt=1.0, constants={
              'a': np.linspace(4e-4, 9e-4, 12), 'k': 3e-3, 'K': 3e-3}, N=12)
    assert {name for name, _ in checked} == set(used)
    assert all(right for _, right in checked)


def test_whole_numbers_stay_exact():
    # They fit into 64 bits, but not into a float. The second node masks a product that does not fit.
    one = np.ones(2, dtype=np.int64)
    model, _ = batch({'R': '3 * (X > 1)', 'S': 'I - L', 'T': 'where(A > 1, I * where(A > 1, 1, 3) - L, 7)'},
                     {'X': '1.5 - R', 'A': '0', 'P': 'S', 'Q': 'T'},
                     {'X': np.array([1.0, 0.3]), 'A': np.array([2.0, 0.5]), 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0, N=2,
                     constants={'I': one * (2**63 - 1), 'L': one * (2**63 - 2)})
    assert model.reaction_solver_stats.node_repeated > 0
    assert model.profiles['P'].tolist() == pytest.approx([1.0, 1.0], abs=1e-9)
    assert model.profiles['Q'].tolist() == pytest.approx([1.0, 7.0], abs=1e-9)
