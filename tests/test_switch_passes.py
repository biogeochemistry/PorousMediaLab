"""When ROS3 mixes the rates of both sides of a switch: only in a call that it cannot solve without (NumPy backend).

See _switches.Order: the first pass without ramps, a strict one with ramps, the repeats without ramps, the last one.
"""

import numpy as np
import pytest

from porousmedialab import Batch, _switches, rosenbrock
from porousmedialab._switches import FIRST, LAST, PLAIN, STRICT
from porousmedialab.desolver import ODESolverError
from tests.test_switch_ramp import BESIDE, K, batch, unit, work

OFF = rosenbrock._CROSSING_LIMIT + 1


@pytest.fixture
def passes(monkeypatch):
    """The passes that the nodes start after their first one."""
    seen, start_next = [], rosenbrock._Integration._next_pass

    def spy(self, failed, *errors):
        start_next(self, failed, *errors)
        if self.ramps is not None:
            seen.extend(self.ramps.order.at[failed].tolist())

    monkeypatch.setattr(rosenbrock._Integration, '_next_pass', spy)
    return seen


def without_ramps(monkeypatch, *model, **options):
    """Return the results of the same model if ROS3 has no ramps, or its error."""
    with monkeypatch.context() as patch:
        patch.setattr(rosenbrock, '_RAMPS', False)
        try:
            return batch(*model, **options)
        except ODESolverError as error:
            return error


def beside(text, dt=1.0, **options):
    """A model of test_switch_ramp with a second comparison next to the threshold X > 1."""
    return ({'R': 'k * (X > 1)', 'S': f'k * ({text})', 'U': 'k * (0.3 + 0.24 * cos(4 * TIME))'},
            {'X': 'U - R', 'Z': '0', 'A': '-A', 'P': 'R', 'Q': 'S'}, {'X': 1.0, 'Z': 1.0, 'A': 0.0, 'P': 0.0, 'Q': 0.0},
            ), dict(steps=round(1 / dt), dt=dt, constants={'k': 5e-4}, **options)


def two_constants(second, **options):
    """Two rates with the thresholds K and L of one species."""
    return ({'R': '5 * (O > K)', 'S': f'3 * ({second})'}, {'O': '1 - R - S', 'P': 'R', 'Q': 'S'},
            {'O': K, 'P': 0.0, 'Q': 0.0}), options


# The exact solution of each model goes to and fro over a threshold, and the steps without ramps are good enough.
SOLVED = {
    # The review found 50 to 180 units too much or too little of Q, Q and W with a ramp in the first pass.
    'a place that is not reached': (
        {'R': 'k * (X > 1)', 'S': 'k * (Y > 1)', 'U': '0.1 * k * (X > Y)', 'V': 'k * (A > 1)'},
        {'X': '0.35 * k - R - U', 'Y': '0.7 * k - S + U', 'A': '0', 'Q': 'V'},
        {'X': 1.0, 'Y': 1.0, 'A': 2.0, 'Q': 0.0}, {'k': 6e-5}, {'X': 1.0, 'Y': 1.0, 'Q': 6e-5}),
    'a small stock beside a large one': (
        {'R': 'k * (X > K)', 'S': 'k * (Y > 1.5e-5)'},
        {'X': '0.5 * k - R', 'Y': '200 * (3e-5 - Y) + 0.5 * k - R', 'Q': 'S'},
        {'X': 3e5, 'Y': 3e-5, 'Q': 0.0}, {'k': 2e-4, 'K': 3e5}, {'X': 3e5, 'Y': 3e-5, 'Q': 2e-4}),
    'a fast species below its threshold': (
        {'R': 'k * (X > K)', 'V': 'k * (0.5776 + 0.2457 * cos(6.542 * TIME))', 'S': '6.756e-4 * (Y > 3.136e-7)'},
        {'X': 'V - R', 'Y': '5461 * (2.463e-7 - Y) + 0.8352 * R', 'Q': 'S'},
        {'X': 0.0193, 'Y': 2.463e-7, 'Q': 0.0}, {'k': 3.422e-4, 'K': 0.0193}, {'X': 0.0193, 'Q': 0.0}),
}


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2, 0.1])
@pytest.mark.parametrize('name', SOLVED)
def test_a_call_that_ros3_solves_has_no_ramps(name, dt, passes, monkeypatch):
    rates, dcdt, start, constants, exact = SOLVED[name]
    options = dict(steps=round(1 / dt), dt=dt, constants=constants)
    model, stats = batch(rates, dcdt, start, **options)
    plain, expected = without_ramps(monkeypatch, rates, dcdt, start, **options)
    assert not passes
    assert all(np.array_equal(model.profiles[species], plain.profiles[species]) for species in start)
    assert work(stats) == work(expected)
    for species, value in exact.items():
        assert model.profiles[species][0] == pytest.approx(value, abs=2 * unit(value))


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2, 0.1])
@pytest.mark.parametrize('switch, dcdt', [('X > K', 'V - R'), ('X < K', 'R - V')])
def test_a_call_that_starts_where_a_ramp_has_held_the_solution(switch, dcdt, dt, passes):
    # After 0.885 days V is for a while larger than k, and X leaves K. If the call before ends a little on that side of
    # K, one step of 0.2 passes K twice, and ROS3 does not see it: 15 units too much of P.
    model, _ = batch({'R': f'k * ({switch})', 'V': 'k * (m + 0.7 * cos(w * TIME + p))'}, {'X': dcdt, 'P': 'R'},
                     {'X': 3.5439947483324055, 'P': 0.0}, steps=round(1 / dt), dt=dt, constants={
                         'K': 3.5439947483324055, 'k': 0.004622301728595389, 'w': 4.701047679640036,
                         'p': 0.9225233702284781, 'm': 0.746315659588871})
    assert STRICT in passes
    assert model.profiles['P'][0] == pytest.approx(0.002394345792, abs=3 * unit(0.0024))


def test_a_large_stock_leaves_its_threshold_in_the_second_call():
    # After 0.6983 days V is larger than k. The first call must end below K also where 1e-14 of X is more than one
    # tolerance unit of Y: else the second call does not see that X passes K, and Y is 29 units off. The limit is 5
    # units: one step of 0.25 passes the time at which X leaves K, and its error estimate accepts it.
    k, leaves, slope, level, small, factor = 0.002455, 0.6983, 0.9071, 1.881e8, 0.1429, 102.6
    for steps in (1, 2):
        model, _ = batch({'R': 'k * (X > K)', 'V': 'k * (1 + c * (TIME - T))'},
                         {'X': 'V - R', 'Y': 'b * (V - R)', 'P': 'R'}, {'X': level, 'Y': small, 'P': 0.03}, steps=steps,
                         dt=0.5, constants={'K': level, 'k': k, 'c': slope, 'T': leaves, 'b': factor})
        time = 0.5 * steps
        away = 0.5 * k * slope * max(0.0, time - leaves) ** 2
        supply = k * time * (1 + slope * (0.5 * time - leaves))
        for species, value in {'X': level + away, 'Y': small + factor * away, 'P': 0.03 + supply - away}.items():
            assert model.profiles[species][0] == pytest.approx(value, abs=5 * unit(value))


@pytest.mark.parametrize('k, start, slope, level, small, factor', [
    (8.6114e-3, 0.88386, 0.34646, 1.256e8, 0.17559, 148.25),  # Y is 8.5 units off if the ramp starts later
    (8.60584e-3, 0.884846, 0.346305, 1.25529e8, 0.175535, 147.953)])  # 5.8 units if the text decides beside the ramp
def test_a_call_that_starts_one_unit_beside_its_threshold(k, start, slope, level, small, factor):
    # The call before it has ended there, because 1e-14 of X is one tolerance unit of Y. The ramp is at the state, and
    # it must decide between the state and K: else X leaves K at a wrong time.
    model = Batch(0.8, 0.2, ode_method='batched_stiff', reaction_backend='numpy', streaming=True)
    for name, value in {'X': level, 'Y': small, 'P': 0.03}.items():
        model.add_species(name, init_conc=value)
    model.constants.update(K=level, k=k, a=start, c=slope, b=factor)
    model.rates.update(R='k * (X < K)', U='k * (a + c * TIME)')
    model.dcdt.update(X='R - U', Y='b * (U - R)', P='R')
    for step in range(1, 5):
        model.step(0.2)
        time = 0.2 * step
        away = 0.5 * k * slope * max(0.0, time - (1 - start) / slope) ** 2
        supply = k * time * (start + 0.5 * slope * time)
        for species, value in {'X': level - away, 'Y': small + factor * away, 'P': 0.03 + supply - away}.items():
            assert model.profiles[species][0] == pytest.approx(value, abs=2 * unit(value))


def test_a_ramp_that_starts_after_many_attempts_has_the_end_test():
    # In the third call the last pass creeps for more than 200 attempts before its ramp starts, and that switches the
    # end test off. The ramp needs the test again: else one step passes the whole call, and Y is 283 units off.
    k, start, slope, level, small, factor = 3.24e-3, 0.684, 0.659, 3.42e7, 0.0604, 1560.0
    model = Batch(0.6, 0.2, ode_method='batched_stiff', reaction_backend='numpy', streaming=True)
    for name, value in {'X': level, 'Y': small, 'P': 0.03}.items():
        model.add_species(name, init_conc=value)
    model.constants.update(K=level, k=k, a=start, c=slope, b=factor)
    model.rates.update(R='k * (X > K)', U='k * (a + c * TIME)')
    model.dcdt.update(X='U - R', Y='b * (U - R)', P='R')
    for _ in range(3):
        model.step(0.2)
    away = 0.5 * k * slope * (0.6 - (1 - start) / slope) ** 2
    assert model.profiles['Y'][0] == pytest.approx(small + factor * away, abs=5 * unit(small + factor * away))


@pytest.mark.parametrize('first, second, beside, other, part, share', [
    (3.9e-8, 0.038, -5.2e-7, 9.3e-7, 0.34, 0.52), (1.6e-7, 5.7e-7, 9.9e-7, -1.7e-7, 0.59, 0.53),
    (1.2e-5, 3.3e-8, -1.4e-7, 9.6e-7, 0.46, 0.67)])
def test_a_call_that_starts_beside_two_ramps_has_no_doubt(first, second, beside, other, part, share, passes):
    # One state is farther from its threshold than the end of its ramp. The comparison of this ramp has another value
    # where the sides of the other one are read, but that is no reason to leave the strict pass.
    k = 1e-3
    model, _ = batch({'R': 'k * (X > K)', 'S': 'k * (Z > L)'}, {'X': 'a * k - R', 'Z': 'b * k - S', 'P': 'R', 'Q': 'S'},
                     {'X': first + beside, 'Z': second + other, 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0,
                     constants={'K': first, 'L': second, 'k': k, 'a': part, 'b': share})
    assert passes == [STRICT]
    for species, value in {'X': first, 'Z': second, 'P': part * k, 'Q': share * k}.items():
        assert model.profiles[species][0] == pytest.approx(value, abs=2 * unit(value))


def test_a_place_where_the_sides_are_read_can_be_far_for_a_small_stock(passes):
    # Much less than 1e-14 of X beside K, the two sides of R are not different. This distance is 45 units of Y.
    model, _ = batch({'R': 'k * (X > K)', 'S': 'k * (Y > 0.05)'},
                     {'X': '0.4 * k - R', 'Y': 'b * (0.4 * k - R)', 'P': 'R', 'Q': 'S'},
                     {'X': 9e8, 'Y': 0.1, 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0,
                     constants={'K': 9e8, 'k': 1e-3, 'b': 500.0})
    assert passes == [STRICT]
    for species, value in {'Y': 0.1, 'P': 4e-4, 'Q': 1e-3}.items():
        assert model.profiles[species][0] == pytest.approx(value, abs=2 * unit(value))


@pytest.mark.parametrize('text', ['X > K', 'X * X > K * K', 'K / X < 1'])
@pytest.mark.parametrize('share, side', [(0.3, 1), (0.7, -1)])
def test_a_call_ends_on_the_side_of_the_shorter_time(share, side, text, passes):
    model, _ = batch({'R': f'k * ({text})'}, {'X': f'{share} * k - R', 'P': 'R'}, {'X': 1.3, 'P': 0.0}, steps=3, dt=0.5,
                     constants={'k': 2.0, 'K': 1.3})
    assert set(passes) == {STRICT}
    assert side * (model.profiles['X'][0] - 1.3) / unit(1.3) == pytest.approx(1e-9, rel=0.2)


def test_the_end_of_a_call_moves_no_small_stock_with_a_large_one(passes):
    # 1e-14 of X beside the threshold, the jump has taken Y 6 units away.
    level, small, k, m = 891818102.1151935, 0.11561398408093757, 0.0013562013799233278, 0.0005170978907840796
    model, _ = batch({'R': 'k * (X > K)'}, {'X': 'm - R', 'Y': 'b * (m - R)', 'P': 'R'},
                     {'X': level, 'Y': small, 'P': 0.1}, steps=1, dt=1.0,
                     constants={'K': level, 'k': k, 'm': m, 'b': 83.31875753933495})
    assert passes == [STRICT]
    for species, value in {'X': level, 'Y': small, 'P': 0.1 + m}.items():
        assert model.profiles[species][0] == pytest.approx(value, abs=2 * unit(value))


@pytest.mark.parametrize('switch, dcdt', [('X > K', 'V - R'), ('X < K', 'R - V')])
def test_the_end_of_a_call_corrects_a_small_stock(switch, dcdt, monkeypatch):
    # A long step on the ramp leaves a little of X beside K. This is much for P, and P is right after the move to K.
    moves, settle = [], _switches.Ramps.settle

    def spy(self, Y, C):
        before = Y[1, 0]
        settle(self, Y, C)
        moves.append((Y[1, 0] - before) / unit(before))

    monkeypatch.setattr(_switches.Ramps, 'settle', spy)
    k, w, p, m = 0.004622301728595389, 4.701047679640036, 0.9225233702284781, 0.746315659588871
    model, _ = batch({'R': f'k * ({switch})', 'V': 'k * (m + 0.7 * cos(w * TIME + p))'}, {'X': dcdt, 'P': 'R'},
                     {'X': 3.5439947483324055, 'P': 0.0}, steps=1, dt=0.2,
                     constants={'K': 3.5439947483324055, 'k': k, 'w': w, 'p': p, 'm': m})
    supply = k * (0.2 * m + 0.7 / w * (np.sin(0.2 * w + p) - np.sin(p)))  # X is at K again after 0.13 days
    assert len(moves) == 1 and abs(moves[0]) > 2.0
    assert model.profiles['P'][0] == pytest.approx(supply, abs=0.5 * unit(supply))


@pytest.mark.parametrize('goal', [np.nan, np.inf, -np.inf])
def test_a_ramp_that_does_not_hold_the_solution_leaves_the_end_of_the_call(goal, monkeypatch):
    ends, settle = [], _switches.Ramps.settle

    def spy(self, Y, C):
        self.goal[:], before = goal, Y.copy()
        settle(self, Y, C)
        ends.append(np.array_equal(Y, before))

    monkeypatch.setattr(_switches.Ramps, 'settle', spy)
    batch({'R': 'k * (X > K)'}, {'X': '0.3 * k - R'}, {'X': K}, steps=1, dt=1.0)
    assert ends == [True]


def test_the_end_of_a_call_reaches_a_bent_threshold(monkeypatch):
    settle = _switches.Ramps.settle

    def moved(self, Y, C):
        Y[0] = 1.3 + 0.003 * unit(1.3)  # one move ends 5e-9 units above the threshold
        settle(self, Y, C)

    monkeypatch.setattr(_switches.Ramps, 'settle', moved)
    model, _ = batch({'R': 'k * (X * X > K * K)'}, {'X': '0.3 * k - R'}, {'X': 1.3}, steps=1, dt=0.5,
                     constants={'k': 2.0, 'K': 1.3})
    assert (model.profiles['X'][0] - 1.3) / unit(1.3) == pytest.approx(1e-9, rel=0.2)


@pytest.mark.parametrize('small', [1.0, 0.1])
def test_the_end_of_a_call_keeps_the_balance(small, monkeypatch):
    # The jump of X on the way to K can take the small species Y through L. Then X ends where it is.
    monkeypatch.setattr(_switches, 'FIRST', LAST)
    monkeypatch.setattr(_switches, '_END', 1e-3)
    model, _ = batch(
        {'R': 'k * (X > K)', 'V': 'k * (0.5776 + 0.2457 * cos(6.542 * TIME))', 'S': '6.756e-4 * (Y > L)'},
        {'X': 'V - R', 'Y': 'f * (r - Y) + 0.8352 * R', 'P': 'R', 'I': 'V', 'Q': 'S'},
        {'X': 0.0193, 'Y': 2.463e-7 * small, 'P': 0.0, 'I': 0.0, 'Q': 0.0}, steps=5, dt=0.2,
        constants={'k': 3.422e-4, 'K': 0.0193, 'f': 5461 / small, 'r': 2.463e-7 * small, 'L': 3.136e-7 * small})
    assert model.profiles['X'][0] + model.profiles['P'][0] - model.profiles['I'][0] == pytest.approx(0.0193, abs=1e-15)


@pytest.mark.parametrize('share', [0.3, 0.7])  # the call ends above K, or below
@pytest.mark.parametrize('level', [5e-16, 1e-14, 1e-9, 1e-3])
def test_the_end_of_a_call_is_not_below_zero(level, share, passes):
    model, _ = batch({'R': 'k * (X > K)'}, {'X': f'{share} * k - R', 'P': 'R'}, {'X': level, 'P': 0.0}, steps=4, dt=0.5,
                     constants={'k': 2.0, 'K': level}, negative_policy='raise', negative_tol=0.0)
    assert STRICT in passes
    assert model.profiles['X'][0] >= 0
    assert model.profiles['X'][0] == pytest.approx(level, abs=0.1 * unit(level))
    assert model.profiles['P'][0] == pytest.approx(4 * share, abs=unit(4 * share))


@pytest.mark.parametrize('end', [0.503, 1.01])
def test_the_end_of_a_call_knows_the_share_of_its_last_step(end, monkeypatch):
    # The supply grows. In the last step, the share of the ramp passes one half, or the solution leaves the ramp.
    moves, settle = [], _switches.Ramps.settle

    def spy(self, Y, C):
        before = Y.copy()
        settle(self, Y, C)
        moves.append(Y[0, 0] - before[0, 0])

    monkeypatch.setattr(_switches.Ramps, 'settle', spy)
    model, _ = batch({'R': 'k * (X > K)'}, {'X': 'k * (a + 0.3 * TIME) - R', 'P': 'R'}, {'X': 0.05, 'P': 0.0}, steps=1,
                     dt=1.0, constants={'K': 0.05, 'k': 0.02, 'a': end - 0.3})
    if end < 1:
        assert (model.profiles['X'][0] - 0.05) / unit(0.05) == pytest.approx(-1e-9, rel=0.2)
    else:
        assert moves == [0.0]


@pytest.mark.parametrize('name, dt, expected', [
    ('square', 1.0, [STRICT]), ('cubic', 1.0, [STRICT, PLAIN]), ('arrives', 0.5, [STRICT, PLAIN] * 2)])
def test_a_doubt_ends_the_strict_pass(name, dt, expected, passes, monkeypatch):
    # Without ramps, the same call needs two passes. So the results of the strict pass leave no trace.
    model, options = beside(BESIDE[name][0], dt)
    one, _ = batch(*model, **options)
    assert passes == expected
    other, plain = without_ramps(monkeypatch, *model, **options)
    assert all(np.array_equal(one.profiles[species], other.profiles[species]) for species in 'XPQ') is (
        PLAIN in expected)
    assert passes.count(PLAIN) == (sum(call.node_repeated for call in plain) if PLAIN in expected else 0)


@pytest.mark.parametrize('end, curvature, supply, after', [
    (5, 3, 4, (-1, 0, 0)), (-1, 3, OFF, (-1, -1, OFF)), (0, 3, 4, (0, -1, 0)), (0, 0, 4, (0, -1, OFF)),
    (-1, -1, 4, (-1, -1, OFF))])
def test_the_repeats_after_the_strict_pass_know_the_tests_of_the_first_one(end, curvature, supply, after):
    solver, node = first_pass(), np.array([0])
    solver.end_tries[0], solver.curvature_rejects[0], solver.crossing_rejects[2, 0] = end, curvature, supply
    error = {0: ('attempt_limit', ODESolverError('first'))}
    solver._next_pass(node, error)
    assert solver.ramps.order.at[0] == STRICT
    assert (solver.end_tries[0], solver.curvature_rejects[0], solver.crossing_rejects[2, 0]) == (0, 0, 0)
    solver.end_tries[0], solver.curvature_rejects[0], solver.crossing_rejects[2, 0] = 7, 1, 1  # of the strict pass
    solver.ramps.on[:] = solver.ramps.any[:] = True
    solver._next_pass(node)
    assert (solver.ramps.order.at[0], solver.ramps.any[0], solver.ramps.on[0, 0]) == (PLAIN, False, False)
    assert (solver.end_tries[0], solver.curvature_rejects[0], solver.crossing_rejects[2, 0]) == after
    assert solver.work.node_repeated == 2


def first_pass(floor=None):
    """A node in the first pass of its call, which has passed a threshold three times."""
    solver = rosenbrock._Integration(np.ones((1, 1)), 1.0, floor)
    solver.ramps = ramps = _switches.Ramps.__new__(_switches.Ramps)
    ramps.order, ramps.on, ramps.any = _switches.Order(1), np.zeros((1, 1), dtype=bool), np.zeros(1, dtype=bool)
    ramps.count, ramps.turns = np.full((1, 1), 3), np.zeros((1, 1), dtype=int)
    return solver


@pytest.mark.parametrize('reason, floor, singular', [
    ('nonfinite_base_rhs', True, False), ('nonfinite_base_rhs', False, True)])
def test_no_last_pass_if_the_caller_repeats_the_call_in_another_way(reason, floor, singular):
    # The batch repeats a call without the 'clip' floor, or with SciPy after a singular tangent.
    solver, node = first_pass(np.zeros(1) if floor else None), np.array([0])
    error = rosenbrock.SingularTangent(0, 0, 0) if singular else ODESolverError('not finite')
    solver._next_pass(node, {0: (reason, error)})
    if floor:
        solver.positivity_rejected[0] = True
    with pytest.raises(type(error)):
        solver._next_pass(node)
    assert solver.ramps.order.at[0] == PLAIN


@pytest.mark.parametrize('steps', [1, 3])
def test_the_last_pass_solves_a_call_that_has_no_other_way(steps, passes, monkeypatch):
    # Two thresholds that are a few tolerances of a comparison apart: a doubt. Without ramps, the run ends.
    model, options = two_constants('O > L', steps=steps, dt=1.0, constants={'L': K + 1e-13})
    assert isinstance(without_ramps(monkeypatch, *model, **options), ODESolverError)
    one, stats = batch(*model, **options)
    assert passes == [STRICT, PLAIN, LAST] * steps
    assert one.profiles['P'][0] + one.profiles['Q'][0] == pytest.approx(steps, abs=unit(steps))


def test_a_comparison_of_comparisons_is_not_the_same_event(passes):
    model, options = two_constants('(O > K) == (K > 0)', steps=1, dt=1.0)
    one, _ = batch(*model, **options)
    assert passes == [STRICT, PLAIN, LAST]
    assert one.profiles['P'][0] + one.profiles['Q'][0] == pytest.approx(1.0, abs=unit(1.0))


@pytest.mark.parametrize('limit', [30, 300])
def test_a_run_that_no_pass_solves_ends_with_the_error_without_ramps(limit, passes, monkeypatch):
    # The thresholds of X, Y and X - Y have no common places beside them, and a comparison must not read one.
    model = ({'R': 'k * (X > 1)', 'S': 'k * (Y > 1)', 'U': '0.1 * k * (X > Y)', 'V': 'k * (A > 1)'},
             {'X': '0.35 * k - R - U', 'Y': '0.7 * k - S + U', 'A': '0', 'Q': 'V'},
             {'X': 1.0, 'Y': 1.0, 'A': 2.0, 'Q': 0.0})
    options = dict(steps=1, dt=1.0, constants={'k': 10.0}, ode_max_substeps=limit)
    plain = without_ramps(monkeypatch, *model, **options)
    with pytest.raises(ODESolverError) as error:
        batch(*model, **options)
    assert str(error.value) == str(plain)
    assert passes[0] == STRICT and passes[-1] == LAST


def test_only_the_strict_pass_has_doubts(passes, monkeypatch):
    # Both nodes have the two thresholds of the test above. The first one begins with the last pass, and ends with it.
    begin = rosenbrock._Integration._with_ramps

    def started(self, *args):
        program = begin(self, *args)
        self.ramps.order.at[:], self.ramps.order.passed[1] = (LAST, STRICT), True
        self.errors[1] = 'attempt_limit', ODESolverError('first')
        return program

    monkeypatch.setattr(rosenbrock._Integration, '_with_ramps', started)
    model, options = two_constants('O > L', steps=1, dt=1.0, constants={'L': K + 1e-13}, N=2)
    one, _ = batch(*model, **options)
    assert passes == [LAST]
    assert one.profiles['P'] + one.profiles['Q'] == pytest.approx(1.0, abs=unit(1.0))


def test_the_nodes_of_a_batch_take_their_own_passes(passes):
    # One without a ramp, two with equal thresholds, one with thresholds far apart, and one for the last pass.
    start, other = np.array([40.0, K, K, K, K]), np.array([K, K, K, 2 * K, K + 1e-13])

    def run(nodes):
        passes.clear()
        model, options = two_constants('O > L', steps=2, dt=1.0, constants={'L': other[nodes]}, N=len(nodes))
        model[2]['O'] = start[nodes]
        one, stats = batch(*model, **options)
        return np.array([one.profiles[name] for name in 'OPQ']), work(stats), sorted(passes)
    together, counts, seen = run([0, 1, 2, 3, 4])
    single = [run([node]) for node in range(5)]
    assert np.array_equal(together, np.hstack([state for state, *_ in single]))
    np.testing.assert_array_equal(counts, np.sum([count for _, count, _ in single], axis=0))
    assert seen == sorted(sum((one for *_, one in single), []))
    assert [one for *_, one in single] == [[], [STRICT] * 2, [STRICT] * 2, [STRICT] * 2, [STRICT, STRICT, PLAIN, PLAIN,
                                                                                       LAST, LAST]]


def test_a_node_that_has_ended_its_call_starts_no_ramp(monkeypatch):
    # The first node leaves its ramp in its last step, after three more passes. Later, the second one comes to Y = 1.
    rest, ends, begin = [], _switches.Ramps.ends, _switches.Ramps._begin

    def passed(self, nodes, middle, seen, accept, more):
        ends(self, nodes, middle, seen, accept, more)
        ended = nodes[accept & ~more]
        self.count[:, ended], self.goal[:, ended] = _switches._PASSES, np.nan

    def spy(self, C, j, nodes, Y, left, home):
        rest.extend(left)
        return begin(self, C, j, nodes, Y, left, home)

    monkeypatch.setattr(_switches.Ramps, 'ends', passed)
    monkeypatch.setattr(_switches.Ramps, '_begin', spy)
    (both, total), *alone = [batch(
        {'R': '5 * (X > 1)', 'S': '5 * (Y > 1)'}, {'X': '1 - R', 'Y': '0.52 - S'}, {'X': 1.0, 'Y': Y}, steps=1, dt=1.0,
        N=np.size(Y)) for Y in (np.array([0.0, 0.5]), 0.0, 0.5)]
    assert len(rest) > 1 and min(rest) > 0
    assert all(both.profiles[name].tolist() == [model.profiles[name][0] for model, _ in alone] for name in 'XY')
    assert work(total) == [tuple(np.sum([work(stats)[0] for _, stats in alone], axis=0))]


def test_a_sink_that_the_steps_without_ramps_never_see(passes, monkeypatch):
    # X comes to K after 0.506 days and stays there. In the repeats without ramps, all rates are read below K.
    supply, level = 3.6806, 1.8625
    model = {'R': '135 * (X > K)'}, {'X': f'{supply} - R', 'P': 'R'}, {'X': 0.0, 'P': 0.0}
    options = dict(steps=3, dt=0.2, constants={'K': level}, negative_policy='raise')
    one, _ = batch(*model, **options)
    assert passes == [STRICT]
    assert one.profiles['X'][0] == pytest.approx(level, abs=0.1 * unit(level))
    assert one.profiles['P'][0] == pytest.approx(0.6 * supply - level, abs=unit(0.35))
    assert without_ramps(monkeypatch, *model, **options)[0].profiles['P'][0] < 0.01


# One event in two texts is no doubt
@pytest.mark.parametrize('second', [
    'O > L', 'O >= L', 'L < O', '1 - (O <= L)', '~(O < L)', '2 * O > 2 * L', 'O / L > 1', 'L / O < 1'])
def test_another_constant_with_the_same_value(second, passes):
    model, options = two_constants(second, steps=3, dt=1.0, constants={'L': K})
    one, stats = batch(*model, **options)
    assert set(passes) == {STRICT}
    assert max(call.node_attempts for call in stats) < 400
    assert [one.profiles[name][0] for name in 'OPQ'] == pytest.approx([K, 3 * 5 / 8, 3 * 3 / 8], abs=unit(1.0))


def test_equal_constants_in_some_nodes_only(passes):
    # S does not act on O, so its comparison belongs to no switch. Nodes 1 and 3 have another threshold for it.
    other = np.array([K, 0.5 * K, K, 2 * K])
    model, stats = batch({'R': '5 * (O > K)', 'S': '3 * (O > L)'}, {'O': '1 - R', 'P': 'R', 'Q': 'S'},
                         {'O': K, 'P': 0.0, 'Q': 0.0}, steps=3, dt=1.0, constants={'L': other}, N=4)
    assert set(passes) == {STRICT}
    assert max(call.max_node_attempts for call in stats) < 400
    assert model.profiles['Q'] == pytest.approx([1.8, 9.0, 1.8, 0.0], abs=2 * unit(1.8))


def runs_that_fail(
        monkeypatch, policy, limit, sink=0.1699, share=0.63, start=0.99932, uptake=70.8, supply=1.24, stock=0.1):
    """The solvers of a call that stops in each pass, with rejections by all tests."""
    solvers, begin = [], rosenbrock._Integration.__init__

    def spy(self, *args):
        begin(self, *args)
        solvers.append(self)

    monkeypatch.setattr(rosenbrock._Integration, '__init__', spy)
    with pytest.raises(ODESolverError, match='attempt_limit'):
        batch({'r': 'ka * X * Z - kb * Y', 'V': 'A / (1e-7 + A)', 'E': f'{sink} * (Q > 1)'},
              {'X': '1 - r', 'Z': '-0.5 - r', 'Y': 'r', 'A': 'F - V', 'Q': f'{share * sink} - E', 'T': 'E', 'W': '-V'},
              {'X': 1.0, 'Z': 1.0, 'Y': 0.1, 'A': 1e-14, 'Q': start, 'T': 2.0, 'W': stock}, steps=1, dt=1.0,
              constants={'ka': uptake, 'kb': 10.0, 'F': supply}, non_negative_rates=False, ode_max_substeps=limit,
              negative_policy=policy)
    return solvers


@pytest.mark.parametrize('most, limit, policy, model', [
    ([10, 6], 52, 'clip', {}),
    ([6], 52, 'allow', {}),
    # The first pass is too short for the strict one.
    ([9, 5], 23, 'clip', dict(sink=0.152, share=0.22, start=1.00056, uptake=88.0, supply=1.12, stock=0.01)),
])
def test_the_largest_number_of_attempts(most, limit, policy, model, passes, monkeypatch):
    # With the 'clip' floor: the first pass, the strict one, three repeats without a test, four passes without the
    # floor and the last one. Then the batch repeats all without 'clip'.
    solvers = runs_that_fail(monkeypatch, policy, limit, **model)
    assert [solver.work.max_node_attempts for solver in solvers] == [limit * count for count in most]
    assert len(passes) == sum(most) - len(most)


@pytest.mark.parametrize('first', [FIRST, LAST])
def test_a_floor_that_refuses_a_step_on_a_ramp_gives_no_repeat(first, monkeypatch):
    # A is used up in the middle of a step. Only a refusal in a pass without ramps leads to one without the floor.
    monkeypatch.setattr(_switches, 'FIRST', first)
    solvers, begin = [], rosenbrock._Integration.__init__

    def spy(self, *args):
        begin(self, *args)
        solvers.append(self)

    monkeypatch.setattr(rosenbrock._Integration, '__init__', spy)
    _, stats = batch({'V': 'A / (1e-7 + A)', 'E': '2 * (Q > 1)'}, {'A': '-V', 'Q': '-E'}, {'A': 0.5, 'Q': 0.5},
                     steps=1, dt=1.0)
    assert stats[0].node_rejected
    assert solvers[0].positivity_rejected[0] == (first == FIRST)


def test_a_node_that_passes_no_threshold_has_no_ramps(passes):
    with pytest.raises(ODESolverError, match='attempt_limit'):
        batch({'R': '(X > 1)'}, {'X': '50 * cos(100 * TIME) - R'}, {'X': 5.0}, steps=1, dt=1.0, ode_max_substeps=20)
    assert not passes


@pytest.mark.parametrize('first, step', [(1.0, 0.0), (0.9, 0.01)])
def test_a_node_on_too_many_thresholds_has_no_ramps(first, step, passes, monkeypatch):
    def model(size):
        start = {f'A{i}': first + step * i for i in range(size)}
        return {}, {name: f'0.4 * (0.5 - where({name} > 1, 1, 0))' for name in start}, start
    most = _switches._MOST
    batch(*model(most), steps=1, dt=1.0)
    assert passes == [STRICT]
    _, stats = batch(*model(most + 1), steps=1, dt=1.0)
    _, expected = without_ramps(monkeypatch, *model(most + 1), steps=1, dt=1.0)
    assert passes == [STRICT, STRICT, PLAIN]
    assert stats[0].node_repeated == expected[0].node_repeated + 1
    assert stats[0].rhs_node_evals < 5 * expected[0].rhs_node_evals


@pytest.mark.parametrize('dt', [0.5, 0.2])
def test_a_doubt_in_a_step_that_ends_without_a_rate(dt, passes):
    # A step on the ramp of K ends below L: another comparison changes, and the root of X - L has no value there.
    model, _ = batch({'R': 'k * (X > K)', 'S': '0.8 * where(X > L, (X - L)**0.5, 0)'},
                     {'X': 'k * (0.65 - 0.2 * TIME) - R', 'P': 'R', 'Q': 'S'}, {'X': 4.6e-6, 'P': 0.0, 'Q': 0.0},
                     steps=round(1 / dt), dt=dt, constants={'K': 4.6e-6, 'L': 4.595e-6, 'k': 2.5e-3})
    assert passes == [STRICT, PLAIN] * round(1 / dt)
    assert model.profiles['P'][0] == pytest.approx(1.375e-3, abs=2 * unit(1.4e-3))
    # A tolerance unit of X is 200 times K - L. So the root is not known better.
    assert model.profiles['Q'][0] == pytest.approx(0.8 * 5e-9**0.5, abs=6 * unit(6e-5))


@pytest.mark.parametrize('last', [False, True])
def test_only_a_short_step_ends_at_a_state_without_rates(last, passes, monkeypatch):
    # At the end of the call the threshold is flat, and the places beside it are not reached.
    lost, steps, places, advance = [], [], _switches.Ramps._places, rosenbrock._Integration._advance

    def place(self, *args):
        X = places(self, *args)
        lost[:] = [np.isnan(X).any()]
        return X

    def go_on(self, nodes, step, trial, factor, accept, *rest):
        steps.extend(step[accept & np.any(lost)])
        advance(self, nodes, step, trial, factor, accept, *rest)

    monkeypatch.setattr(_switches.Ramps, '_places', place)
    monkeypatch.setattr(rosenbrock._Integration, '_advance', go_on)
    other = '(X > K) == (K > 0)' if last else 'X > 2'  # the first one is a doubt
    model, _ = batch({'R': 'k * ((X - K) * ((1 - TIME)**2 + (X - K)**2) > 0)', 'S': other},
                     {'X': '0.5 * k - R', 'P': 'R', 'Q': 'S'}, {'X': 0.05, 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0,
                     constants={'k': 2.0, 'K': 0.05})
    assert passes[-1] == (LAST if last else STRICT)
    assert steps and max(steps) < 1e-9
    assert model.profiles['P'][0] == pytest.approx(1.0, abs=unit(1.0))


@pytest.mark.parametrize('last', [False, True])
def test_a_short_step_inside_a_call_ends_at_a_state_with_rates(last, monkeypatch):
    steps, ends, advance = (getattr(rosenbrock._Integration, name) for name in ('_steps', '_ends', '_advance'))
    seen, here = [], 1.0 - 1e-10 if last else 0.4  # a short step from here ends without rates

    def short(self, nodes, *args):
        step, left = steps(self, nodes, *args), here - self.t[nodes]
        if not seen and self.ramps is not None and self.ramps.any[nodes].all():
            step[:] = np.minimum(step, np.where(left > 0.0, left, np.minimum(1.0 - self.t[nodes], 2e-10)))
        return step

    def lose(self, program, constants, nodes, *args):
        rates, data = ends(self, program, constants, nodes, *args)
        if not seen and self.ramps is not None and self.ramps.any[nodes].all() and self.t[nodes] >= here:
            rates = np.full_like(rates, np.nan)
            seen.append(None)
        return rates, data

    def go_on(self, nodes, step, trial, factor, accept, *rest):
        if seen == [None]:
            seen[:] = [bool(accept[0])]
        advance(self, nodes, step, trial, factor, accept, *rest)

    for name, spy in (('_steps', short), ('_ends', lose), ('_advance', go_on)):
        monkeypatch.setattr(rosenbrock._Integration, name, spy)
    model, _ = batch({'R': 'k * (X > K)', 'S': '(X > 2)'}, {'X': '0.5 * k - R', 'P': 'R', 'Q': 'S'},
                     {'X': 0.05, 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0, constants={'k': 2.0, 'K': 0.05})
    assert seen == [last]
    assert model.profiles['P'][0] == pytest.approx(1.0, abs=unit(1.0))


def test_a_node_without_ramps_can_end_at_a_state_without_rates(monkeypatch):
    # The supply of A has no value at the end of the call. The last node is on a ramp, and it has such a value. B makes
    # the steps short: another node comes to the end of its call with a step that the last node accepts too.
    wave, together, advance = np.append(np.linspace(22.0, 57.0, 8), 50.0), [], rosenbrock._Integration._advance

    def run(nodes):
        last = wave[nodes] == 50.0
        return batch({'R': '5 * (X > 1)', 'V': '1e-30 * (L - TIME)**-0.25'},
                     {'X': '1 - R', 'A': 'V', 'B': 'cos(W * TIME)'},
                     {'X': np.where(last, 1.0, 9.0), 'A': 0.0, 'B': 0.0}, steps=1, dt=1.0, N=last.size,
                     constants={'L': np.where(last, 2.0, 1.0 - 1e-12), 'W': wave[nodes]})

    def spy(self, nodes, step, trial, factor, accept, *rest):
        ends = accept & (self.t[nodes] + step >= 1.0 - 1e-13)
        together.append(nodes[-1] == 8 and accept[-1] and self.ramps.any[8] and ends[:-1].any())
        advance(self, nodes, step, trial, factor, accept, *rest)

    others, ramp = run(slice(8)), run(slice(8, 9))
    monkeypatch.setattr(rosenbrock._Integration, '_advance', spy)
    model, stats = run(slice(9))
    assert any(together)
    for name in 'XAB':
        assert model.profiles[name].tolist() == [*others[0].profiles[name], *ramp[0].profiles[name]]
    assert work(stats) == [tuple(np.sum([work(others[1])[0], work(ramp[1])[0]], axis=0))]


@pytest.mark.parametrize('level, scale', [(1.0, 1e-7), (1e7, 1.0), (1e8, 1.0)])
def test_a_small_stock_that_changes_with_a_large_one(level, scale, passes):
    # One reaction uses up both. The second comparison changes also where Y is 28 tolerance units lower, and the
    # solution does not come there.
    model, _ = batch({'R': 'k * (X > K)', 'S': 'k * ((X - K) * (Y - 0.0194) > 0)'},
                     {'X': 'f * (0.5 * k - R)', 'Y': '0.5 * k - R', 'P': 'R', 'Q': 'S'},
                     {'X': level, 'Y': 0.02, 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0,
                     constants={'K': level, 'k': 1e-3, 'f': scale})
    assert passes == [STRICT]
    assert [model.profiles[name][0] for name in 'PQ'] == pytest.approx([5e-4] * 2, abs=2 * unit(5e-4))


@pytest.mark.parametrize('dt', [1.0, 0.2])
def test_a_threshold_six_units_from_a_small_stock_beside_a_large_one(dt, passes):
    # X and Y change together. 1e-13 of X is ten tolerance units of Y.
    level, small, gap, k = 944475697.5048876, 0.008223826431255729, 5.6679095274609054e-05, 0.0011313483963504981
    model, _ = batch({'R': 'k * (X > K)', 'S': 'k * ((X - K) * (Y - L + gap) > 0)'},
                     {'X': '0.5 * k - R', 'Y': '0.5 * k - R', 'P': 'R', 'Q': 'S'},
                     {'X': level, 'Y': small, 'P': 0.0, 'Q': 0.0}, steps=round(1 / dt), dt=dt,
                     constants={'K': level, 'L': small, 'gap': gap, 'k': k})
    assert STRICT in passes
    for species, value in {'Y': small, 'P': 0.5 * k, 'Q': 0.5 * k}.items():
        assert model.profiles[species][0] == pytest.approx(value, abs=3 * unit(value))


@pytest.mark.parametrize('level, amount', [(0.0324, 0.0), (0.0162, 1e-3)])
def test_a_fast_species_that_cannot_reach_its_threshold(level, amount, passes):
    # Y stays between 0.027 and 0.0271.
    model, _ = batch({'R': 'k * (X > K)', 'S': '1e-3 * (Y > L)'},
                     {'X': '0.4 * k - R', 'Y': '2e12 * (0.027 - Y) + R', 'P': 'R', 'Q': 'S'},
                     {'X': 5e8, 'Y': 0.027, 'P': 0.0, 'Q': 0.0}, steps=1, dt=1.0,
                     constants={'K': 5e8, 'k': 2e8, 'L': level})
    assert passes == [STRICT]
    assert model.profiles['Q'][0] == pytest.approx(amount, abs=2 * unit(amount))
    assert model.profiles['P'][0] == pytest.approx(8e7, rel=1e-3)


@pytest.mark.parametrize('dt', [1.0, 0.5, 0.2])
def test_a_ramp_that_the_solution_has_left_does_not_start_again(dt, passes):
    # The supply grows. After 0.6 days X leaves K, and soon it rests at L, 0.3 tolerance units higher.
    gap = 0.3 * unit(0.03)
    model, _ = batch({'R': 'k * (X > K)', 'S': 'k * (X > L)'},
                     {'X': 'k * (0.58 + 0.7 * TIME) - R - S', 'P': 'R', 'Q': 'S'}, {'X': 0.03, 'P': 0.0, 'Q': 1.0},
                     steps=round(1 / dt), dt=dt, constants={'k': 0.05, 'K': 0.03, 'L': 0.03 + gap})
    assert set(passes) == {STRICT}
    expected = {'X': 0.03 + gap, 'P': 0.0437, 'Q': 1.0028 - gap}
    for species, value in expected.items():
        assert model.profiles[species][0] == pytest.approx(value, abs=5 * unit(value))


@pytest.mark.parametrize('k', [0.016, 0.02])
def test_a_ramp_beside_a_root(k, passes):
    # X has a tolerance unit of 1.3e-6, and the root starts 2.6e-9 below K. A ramp as wide as the jump moves X too far.
    model, _ = batch({'R': 'k * (X > K)', 'S': '2.5 * where(X > L, (X - L)**0.5, 0)'},
                     {'X': 'k * (0.4 + 0.2 * TIME) - R', 'P': 'R', 'Q': 'S'}, {'X': 3e-4, 'P': 0.0, 'Q': 1.0}, steps=1,
                     dt=1.0, constants={'k': k, 'K': 3e-4, 'L': 3e-4 - 2.6e-9})
    assert passes == [STRICT]
    assert model.profiles['P'][0] == pytest.approx(0.5 * k, abs=unit(0.5 * k))
    assert model.profiles['Q'][0] == pytest.approx(1.0, abs=unit(1.0))


@pytest.mark.parametrize('fault', ['place', 'rates'])
def test_a_strict_pass_that_fails_leaves_no_trace(fault, passes, monkeypatch):
    # The place beside a bent threshold needs more than one move, or the rates on a ramp are not finite.
    model = {'R': 'k * (X * X - K * X > 0)', 'S': 'k * (X > K)'}, {
        'X': 'a + cos(400 * TIME) - R', 'P': 'R', 'Q': 'S'}, {'X': 0.06, 'P': 0.0, 'Q': 0.0}
    options = dict(steps=1, dt=0.01)
    plain, _ = without_ramps(monkeypatch, *model, **options)
    if fault == 'place':
        monkeypatch.setattr(_switches, '_MOVES', 1)
    else:
        evaluate = _switches.Ramps._evaluate
        monkeypatch.setattr(_switches.Ramps, '_evaluate', lambda self, name, *state: [
            value * (np.nan if name == 'rhs' and self.any[state[2]].any() else 1.0)
            for value in evaluate(self, name, *state)])
    one, _ = batch(*model, **options)
    assert passes[:2] == [STRICT, PLAIN]
    assert all(np.array_equal(one.profiles[name], plain.profiles[name]) for name in 'XPQ')
