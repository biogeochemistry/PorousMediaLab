"""A step whose second stage finds a curved clamp below its threshold is compared with its two halves."""

import numpy as np
import pytest

from porousmedialab import Batch, _ros3_numba, reaction_backend, reaction_ir, reaction_lowering, rosenbrock

CONSTANTS = dict(k=1e5, kd=1e5, K=1.0, u=1.5, v=0.5, h=0.01, a=0.5, b=1.5)
COUNTS = ('node_attempts', 'rhs_node_evals', 'jac_node_evals', 'lu_node_factors', 'node_crossing_unresolved')
MINERAL = dict(Fe=1.0, S=1.0 + 1e-9, M=0.2)
PAIR = dict(R='k * (Fe * S - K)', D='kd * M * (K - Fe * S)')
CHANGE = dict(Fe='u - R + D', S='v - R + D', M='R - D')


def _program(rates, change, names, N=1, constants=None, **options):
    return reaction_ir.compile_reactions(names, {}, CONSTANTS | (constants or {}), rates, change, N=N, **options)


def _integrate(program, state, dt=0.3, constants=None, **options):
    options = dict(rtol=1e-3, atol=1e-6, max_attempts=10_000) | options
    return rosenbrock.integrate(program, state, dt, CONSTANTS | (constants or {}), **options)


def _column(species):
    return np.array([[value] for value in species.values()], dtype=float)


def _without(monkeypatch):
    monkeypatch.setattr(rosenbrock._Integration, '_control_curved', lambda *_: None)


def _limit(monkeypatch, attempts):
    """Let the check of curved arguments see another limit than the solver."""
    original = rosenbrock._Integration._control_curved
    monkeypatch.setattr(rosenbrock._Integration, '_control_curved',
                        lambda self, *args: original(self, *args[:-1], attempts))


@pytest.mark.parametrize('rate, curved', [
    ('k * (Fe * S - K)', (0,)), ('k * M * (Fe - K)', (0,)), ('k * (1 - K / Fe)', (0,)), ('k * (log(Fe) - a)', (0,)),
    ('k * M * where(Ca > K, Ca - K, 0)', (0,)),
    ('k * (Fe - K)', ()), ('k * (Fe + 2 * S - K)', ()), ('k * (where(Fe > a, Fe, 2 * Fe) - K)', ()),
    ('k * where(Ca > K, Ca - K, 0)', ()),
])
def test_curved_argument_is_found_in_the_model(rate, curved):
    program = _program(dict(R=rate), dict(Fe='-R', S='-R', M='R', Ca='-R'), [*MINERAL, 'Ca'])
    assert len(program.crossings) == 1 and program.ir.curved == curved


@pytest.mark.parametrize('species, rates, change, constants', [
    (MINERAL, PAIR, CHANGE, {}),
    (dict(Fe=0.45, S=(1 + 1e-10) / 0.45, M=0.4, Cd=0.9, U=0.1),
     dict(R='k * (Fe * S - 1)', D='b * k * M * (1 - Fe * S)', Q='x * R * Cd'),
     dict(Fe='u - R + D', S='v - R + D', M='R - D', Cd='-Q', U='Q'), dict(k=3.6e4, b=0.1, x=7.5, u=0.36, v=0.2)),
    (dict(Fe=1.14, S=(1 + 1e-10) / 1.14, M=0.15, Cd=0.3, U=0.0),
     dict(R='k * (Fe * S - 1) * Fe / (Fe + h)', D='b * k * M / (M + h) * (1 - Fe * S)', Q='R * Cd / Fe'),
     dict(Fe='u - R + D', S='v - R + D', M='R - D', Cd='-Q', U='Q'), dict(k=7.3e4, b=0.03, h=0.0044, u=0.85, v=0.93)),
])
def test_minerals_with_a_supply(species, rates, change, constants):
    program = _program(rates, change, [*species], constants=constants)
    y, _ = _integrate(program, _column(species), constants=constants)
    fine, _ = _integrate(program, _column(species), constants=constants, rtol=1e-6, atol=1e-9)
    scale = 1e-6 + 1e-3 * np.maximum(fine, _column(species))
    assert (np.abs(y - fine) / scale).max() < 5


def test_saturated_mineral_matches_closed_form_limit():
    # At k = 1e6 without dissolution, Fe * S = 1 and Fe - S = (Fe0 - S0) + (u - v) * t to O(1 / k).
    dt, constants = 0.3, dict(k=1e6, K=1.0, u=1.5, v=0.5)
    program = _program(dict(R='k * (Fe * S - K)'), dict(Fe='u - R', S='v - R', M='R'), [*MINERAL], constants=constants)
    y, _ = _integrate(program, _column(MINERAL), dt, constants)
    diff = (MINERAL['Fe'] - MINERAL['S']) + (constants['u'] - constants['v']) * dt
    fe = 0.5 * (diff + np.hypot(diff, 2.0))
    exact = np.array([[fe], [1.0 / fe], [MINERAL['M'] + MINERAL['Fe'] + constants['u'] * dt - fe]])
    scale = 1e-6 + 1e-3 * np.maximum(exact, _column(MINERAL))
    assert (np.abs(y - exact) / scale).max() < 1.0


@pytest.mark.usefixtures('older_checks_alone')
def test_the_step_keeps_the_end_of_its_halves(monkeypatch):
    # One step passes the error test. Its halves differ by less than one unit, and they are closer to the solution.
    state, constants = _column(dict(Fe=1.0, S=1.0 + 1e-3, M=0.2)), dict(k=1e6, kd=0.0)
    program = _program(PAIR, CHANGE, [*MINERAL])
    y, work = _integrate(program, state, 1e-2, constants)
    fine, _ = _integrate(program, state, 1e-2, constants, rtol=1e-9, atol=1e-12, max_attempts=1_000_000)
    _without(monkeypatch)
    plain, reference = _integrate(program, state, 1e-2, constants)
    assert work.node_attempts == reference.node_attempts and work.node_crossing_unresolved == 0
    assert np.abs(y - fine).max() < 0.1 * np.abs(plain - fine).max()
    checks = work.jac_node_evals - reference.jac_node_evals
    assert checks > 0 and work.rhs_node_evals - reference.rhs_node_evals == 3 * checks
    assert work.lu_node_factors - reference.lu_node_factors == 2 * checks


@pytest.mark.usefixtures('older_checks_alone')
@pytest.mark.parametrize('row, scale', [(3, 1e-3 + 1e-3), (4, 2e-3 + 1e-3)])
@pytest.mark.parametrize('units, factor', [(0.999, None), (1.001, 0.85), (4.0, 0.45), (100.0, 0.2)])
def test_ends_agree_within_one_unit_of_the_tolerance(monkeypatch, row, scale, units, factor):
    # A falls from 1.0 to 0.5, B rises from 0.5 to 1.0. The scale uses the larger value and the atol of the species.
    program = _program(PAIR, CHANGE | dict(A='-50', B='50'), [*MINERAL, 'A', 'B'])
    state, steps = _column(MINERAL | dict(S=1.0 + 1e-6, A=1.0, B=0.5)), []
    advance = rosenbrock._Integration._advance

    def record(self, nodes, step, trial, factor, accept, positivity=None):
        steps.append((accept[0], factor[0], trial[row, 0]))
        return advance(self, nodes, step, trial, factor, accept, positivity)

    def halves(self, program, constants, nodes, h, y):
        end = rosenbrock._ros3_step(program, constants, nodes, y, self.f[:, nodes], self.J[nodes], 2 * h, self.eye,
                                    rosenbrock._Work())[0]
        if not steps:
            end[row] += units * scale
        return end, end

    monkeypatch.setattr(rosenbrock._Integration, '_advance', record)
    monkeypatch.setattr(rosenbrock._Integration, '_halves', halves)
    _integrate(program, state, 1e-2, dict(k=1e6, kd=0.0), atol=np.array([1e-6, 1e-6, 1e-6, 1e-3, 2e-3]))
    accepted, used, value = steps[0]
    if factor is None:
        assert accepted and value == pytest.approx((0.5, 1.0)[row - 3] + units * scale, abs=1e-12)
    else:
        assert not accepted and used == pytest.approx(factor)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
def test_second_stage_exactly_at_the_threshold_is_not_checked(backend):
    if backend == 'compiled':
        pytest.importorskip('numba')
    dt = 0.1
    threshold = 2.0 - rosenbrock._GAMMA * dt
    assert 1.0 * (2.0 + (-rosenbrock._GAMMA * dt)) - threshold == 0.0
    model = Batch(dt, dt, ode_method='batched_stiff', reaction_backend=backend)
    for name, value in dict(Fe=1.0, S=2.0, M=0.0).items():
        model.add_species(name, value)
    model.constants.update(k=1e-6, K=threshold)
    model.rates.update(R='k * (Fe * S - K)')
    model.dcdt.update(Fe='0', S='-1', M='R')
    model.solve(verbose=False)
    stats = model.reaction_solver_stats
    assert stats.last_backend == backend
    assert (stats.node_attempts, stats.rhs_node_evals, stats.jac_node_evals, stats.lu_node_factors) == (1, 3, 1, 1)


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
def test_a_species_that_falls_through_its_floor_costs_no_retries(backend):
    # Both ends are below the floor. The check at the end of the reaction call reports this.
    if backend == 'compiled':
        pytest.importorskip('numba')
    stats = {}
    for policy in ('clip', 'allow'):
        model = Batch(1e-2, 1e-2, ode_method='batched_stiff', reaction_backend=backend, negative_policy=policy,
                      negative_tol=1e-6)
        for name, value in (MINERAL | dict(S=1.0 + 1e-6, P=-8e-7)).items():
            model.add_species(name, value)
        model.constants.update(k=1e6, kd=0.0, K=1.0, u=1.5, v=0.5)
        model.rates.update(PAIR)
        model.dcdt.update(CHANGE | dict(P='-1e-4'))
        model.solve(verbose=False)
        assert model.reaction_solver_stats.last_backend == backend
        stats[policy] = model.reaction_solver_stats
        if policy == 'allow':
            assert model.species['P']['concentration'][0, -1] < -1e-6
    assert stats['clip'].clipped_entries == 1 and stats['clip'].node_rejected == 0
    for count in (*COUNTS, 'node_rejected'):
        assert getattr(stats['clip'], count) == getattr(stats['allow'], count)


def _halves(monkeypatch, change):
    """Let ``change(end, nodes)`` replace the end of the halves."""
    original = rosenbrock._Integration._halves

    def halves(self, program, constants, nodes, h, y):
        half, end = original(self, program, constants, nodes, h, y)
        return half, change(end, nodes)

    monkeypatch.setattr(rosenbrock._Integration, '_halves', halves)


@pytest.mark.parametrize('halves', [
    lambda end, nodes: end + 0.1, lambda end, nodes: np.full_like(end, np.inf),
    lambda end, nodes: np.where(np.arange(len(end))[:, None] == 2, np.nan, end)])
def test_used_up_retries_keep_the_ordinary_step(monkeypatch, halves):
    program = _program(PAIR, CHANGE, [*MINERAL])
    _limit(monkeypatch, 0)
    _halves(monkeypatch, halves)
    y, work = _integrate(program, _column(MINERAL))
    _without(monkeypatch)
    plain, reference = _integrate(program, _column(MINERAL))
    assert y.tobytes() == plain.tobytes() and work.node_attempts == reference.node_attempts
    assert work.node_crossing_unresolved > reference.node_crossing_unresolved


@pytest.mark.parametrize('value', [np.nan, np.inf])
def test_halves_without_a_value_cost_retries_and_do_not_stop_the_run(monkeypatch, value):
    # The check asks for retries in the first half of the attempts only. With all of them, this run would stop.
    program = _program(PAIR, CHANGE, [*MINERAL])
    _halves(monkeypatch, lambda end, nodes: np.full_like(end, value))
    y, work = _integrate(program, _column(MINERAL), max_attempts=100)
    assert np.isfinite(y).all() and work.node_crossing_unresolved > 0 and work.node_attempts >= 50
    _limit(monkeypatch, 1_000_000)
    with pytest.raises(rosenbrock.ODESolverError, match='attempt_limit'):
        _integrate(program, _column(MINERAL), max_attempts=100)


def test_smallest_possible_step_is_accepted_as_unresolved(monkeypatch):
    program, checks = _program(PAIR, CHANGE, [*MINERAL]), []

    def disagree(end, nodes):
        checks.append(nodes)
        return np.full_like(end, np.inf) if 3 < len(checks) < 60 else end

    _halves(monkeypatch, disagree)
    monkeypatch.setattr(type(program), 'rhs_clamps', lambda self, y, constants, nodes: np.full((2, len(nodes)), -1.0))
    y, work = _integrate(program, _column(MINERAL), max_attempts=1_000_000)
    assert np.isfinite(y).all() and work.node_crossing_unresolved > 0


def test_halves_below_the_floor_are_not_kept(monkeypatch):
    # Agreement within the tolerance, but Z is below its floor.
    names = [*MINERAL, 'Z']
    program = _program(PAIR, CHANGE | dict(Z='0'), names)
    state, lower = np.vstack([_column(MINERAL), [[0.0]]]), np.full(4, -1e-9)

    def below(end, nodes):
        end[3] = -1e-7
        return end

    _halves(monkeypatch, below)
    y, _ = _integrate(program, state, lower=lower)
    assert (y[3] >= -1e-9).all()
    _limit(monkeypatch, 0)
    y, work = _integrate(program, state, lower=lower)
    assert (y[3] >= -1e-9).all() and work.node_crossing_unresolved > 0


PULSES = 'a + b * Z + where(abs(Z - 0.0032) < 1e-4, p, 0) + where(abs(Z - 0.0082) < 1e-4, q, 0)'


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
@pytest.mark.parametrize('start, constants, rejected', [
    (-8e-7, dict(p=1.9e-4, q=-2.4e-4, a=-1e-5, b=0.0), True),  # first half above zero, second below the floor
    (-8e-7, dict(p=0.0, q=-1e-4, a=-1e-5, b=0.0), True),  # P falls below zero all the time, only halves cross floor
    (2e-6, dict(p=0.0, q=0.0, a=-0.006, b=1.0), True),  # first half below the floor, second above
    (-8e-7, dict(p=-1e-4, q=1e-4, a=-1e-5, b=0.0), False),  # moving down in [floor, 0): first-half dip not guarded
    (-8e-7, dict(p=-1e-4, q=1e-4, a=1e-5, b=0.0), True),  # moving up in [floor, 0): first-half dip is guarded
])
def test_halves_do_not_cross_a_floor_that_the_step_respects(backend, start, constants, rejected):
    # Z is the time. The whole step sees no pulse, the halves do.
    if backend == 'compiled':
        pytest.importorskip('numba')
    model = Batch(1e-2, 1e-2, ode_method='batched_stiff', reaction_backend=backend, negative_policy='raise',
                  negative_tol=1e-6)
    for name, value in dict(Fe=1.0, S=1.0 + 1e-6, M=0.2, Z=0.001, P=start).items():
        model.add_species(name, value)
    model.constants.update(k=1e6, **constants)
    model.rates.update(R='k * (Fe * S - 1)')
    model.dcdt.update(Fe='1.5 - R', S='0.5 - R', M='R', Z='1', P=PULSES)
    model.solve(verbose=False)
    stats = model.reaction_solver_stats
    assert stats.last_backend == backend and (stats.node_rejected > 0) is rejected and stats.node_crossing_unresolved == 0


@pytest.mark.usefixtures('older_checks_alone')
@pytest.mark.parametrize('place', [rosenbrock._GAMMA, 1.0, 1.0 + rosenbrock._GAMMA])
@pytest.mark.parametrize('rate', ['0 * 10 ** where(abs(Z - w) < 1e-7, -1, 0)', '0 * log(abs(Z - w) - 1e-7)'])
def test_rate_without_a_value_in_a_half_step(monkeypatch, rate, place):
    # Z is the time. The first rate raises an error, the second one is NaN.
    monkeypatch.setitem(reaction_ir._KERNEL_SCOPE, '_power', lambda base, exponent: base ** exponent)
    names, dt, middle, ends = [*MINERAL, 'Z', 'P'], 1e-2, [], []
    rates, change = PAIR | dict(Q=rate), CHANGE | dict(Z='1', P='Q')
    state = np.vstack([np.repeat(_column(MINERAL | dict(S=1.0 + 1e-3)), 3, axis=1), np.zeros((2, 3))])
    constants = dict(k=1e6, kd=0.0, w=np.full(3, 9.0))
    original = rosenbrock._Integration._halves

    def halves(self, program, constants, nodes, h, y):
        middle.append(y[3, 0] + place * h[0])
        half, end = original(self, program, constants, nodes, h, y)
        ends.append(end)
        return half, end

    monkeypatch.setattr(rosenbrock._Integration, '_halves', halves)
    program = _program(rates, change, names, 3, constants)
    plain, reference = _integrate(program, state, dt, constants)
    ends.clear()
    constants['w'][1] = middle[0]
    y, work = _integrate(program, state, dt, constants)
    end = next(end for end in ends if end.shape[1] == 3)
    assert np.isinf(end).all(axis=0).tolist() == [False, True, False]
    assert np.isfinite(y).all() and work.node_rejected > reference.node_rejected
    assert y[:, [0, 2]].tobytes() == plain[:, [0, 2]].tobytes()
    single = _program(rates, change, names, 1, constants)
    alone = [_integrate(single, state[:, [node]], dt, constants | dict(w=constants['w'][[node]]))[1]
             for node in range(3)]
    for count in COUNTS:
        assert sum(getattr(one, count) for one in alone) == getattr(work, count)
    _limit(monkeypatch, 0)
    _, work = _integrate(program, state, dt, constants)
    assert work.node_attempts == reference.node_attempts and work.node_crossing_unresolved == 1


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
@pytest.mark.parametrize('case, expected', [
    ('nan_stage2', (11, 4, 6, 3)),
    ('singular_lu', (10, 4, 6, 3)),
    ('overflow_end', (11, 4, 6, 3)),
])
def test_failed_first_half_counters_match_compiled_dense(monkeypatch, backend, case, expected):
    if backend == 'compiled':
        pytest.importorskip('numba')
        monkeypatch.setattr(reaction_backend, '_STAGE_LU', 'dense')
    dt = 1e-2
    model = Batch(dt, dt, ode_method='batched_stiff', reaction_backend=backend, negative_policy='allow')
    p0 = 1.797e308 if case == 'overflow_end' else 0.0
    for name, value in dict(Fe=1.0, S=1.0 + 1e-6, M=0.2, Z=0.0, P=p0).items():
        model.add_species(name, value)
    if case == 'overflow_end':
        model.constants.update(k=1e6, w=rosenbrock._GAMMA * (dt / 2), big=2e307)
        model.rates.update(R='k * (Fe * S - 1)', Q='where(abs(Z - w) < 1e-7, big, 0)')
        model.dcdt.update(Fe='1.5 - R', S='0.5 - R', M='R', Z='1', P='Q')
    else:
        w = rosenbrock._GAMMA * (dt / 2) if case == 'nan_stage2' else 9.0
        s = 1.0 / (rosenbrock._GAMMA * (dt / 2)) if case == 'singular_lu' else 0.0
        model.constants.update(k=1e6, w=w, s=s)
        model.rates.update(R='k * (Fe * S - 1)', Q='0 * log(abs(Z - w) - 1e-7)')
        model.dcdt.update(Fe='1.5 - R', S='0.5 - R', M='R', Z='1', P='s * P + Q')
    model.solve(verbose=False)
    stats = model.reaction_solver_stats
    assert stats.last_backend == backend
    assert (stats.rhs_node_evals, stats.jac_node_evals, stats.lu_node_factors, stats.node_attempts) == expected


@pytest.mark.parametrize('floors', [False, True])
def test_result_of_a_cell_does_not_depend_on_its_neighbours(floors):
    # With floors, the cells where Z runs out start over with another floor than the other cells.
    size, random = 40, np.random.default_rng(3)
    Fe = 10 ** random.uniform(-3, 1, size)
    S = (1 + 10 ** random.uniform(-9, -1, size)) / Fe
    state = np.array([Fe, S, random.uniform(0, 1, size), np.full(size, 0.1)])
    constants = dict(k=10 ** random.uniform(2, 7, size), kd=10 ** random.uniform(2, 7, size),
                     u=random.uniform(0, 3, size), v=random.uniform(-1, 1, size) * 0.3 / Fe,
                     w=1.0 * (random.random(size) < 0.2))
    names, change = [*MINERAL, 'Z'], CHANGE | dict(Z='-w')
    options = dict(lower=np.zeros(4), repeat_lower=np.full(4, -np.inf)) if floors else {}
    y, work = _integrate(_program(PAIR, change, names, size, constants), state, constants=constants, **options)
    single = [_integrate(_program(PAIR, change, names, constants=constants), state[:, [node]],
                         constants={name: value[[node]] for name, value in constants.items()}, **options)
              for node in range(size)]
    assert 0 < len(work.repeated) < size or not floors
    assert np.hstack([end for end, _ in single]).tobytes() == y.tobytes()
    for count in COUNTS:
        assert sum(getattr(one, count) for _, one in single) == getattr(work, count)


def test_used_up_retries_keep_the_check_of_late_starts(monkeypatch):
    # Cal starts at the end of the only step. The other mineral has no retry left.
    _limit(monkeypatch, 0)
    _halves(monkeypatch, lambda end, nodes: end + 0.1)
    species, constants = MINERAL | dict(Ca=0.0, Cal=0.0), dict(z=0.66)
    rates, change = PAIR | dict(G='1e6 * (Ca - z)'), CHANGE | dict(Ca='5 - G', Cal='G')
    y, work = _integrate(_program(rates, change, [*species], constants=constants), _column(species), 0.138, constants)
    assert y[4, 0] == pytest.approx(0.69 - 0.66, abs=1e-3) and work.node_crossing_unresolved > 0


@pytest.mark.parametrize('retries', [0, 24])
def test_a_step_counts_once_as_unresolved(monkeypatch, retries):
    # The curved arguments have no retry left. Without retries, the two other checks accept their steps as well.
    _limit(monkeypatch, 0)
    _halves(monkeypatch, lambda end, nodes: end + 0.1)
    monkeypatch.setattr(rosenbrock, '_CROSSING_LIMIT', retries)
    steps, curved, late = [], rosenbrock._Integration._control_curved, rosenbrock._Integration._control_late_starts

    def control_curved(self, *args):
        steps.append([args[-2]])
        return curved(self, *args)

    def control_late_starts(self, *args):
        steps[-1].extend(args[-2:])
        return late(self, *args)

    monkeypatch.setattr(rosenbrock._Integration, '_control_curved', control_curved)
    monkeypatch.setattr(rosenbrock._Integration, '_control_late_starts', control_late_starts)
    species, constants = MINERAL | dict(Ca=0.0, Cal=0.0), dict(z=0.66)
    rates, change = PAIR | dict(G='1e6 * (Ca - z)'), CHANGE | dict(Ca='5 - G', Cal='G')
    _, work = _integrate(_program(rates, change, [*species], constants=constants), _column(species), 0.138, constants)
    hidden, accept, unresolved = np.array(steps)[..., 0].T
    assert work.node_crossing_unresolved == (accept & (hidden | unresolved)).sum()
    assert (hidden & (~accept if retries else unresolved)).any()


@pytest.mark.parametrize('rates, change', [
    (dict(R='k * (Fe - K)', D='kd * (K - Fe)'), dict(Fe='u - R + D', S='-R', M='R - D')),
    (dict(R='k * Fe * S'), dict(Fe='u - R', S='-R', M='R')),
    # The second stage finds R below zero, by less than the tolerance.
    (dict(R='h * (S - K)'), dict(Fe='0', S='-h - R', M='R'))])
def test_model_without_a_curved_clamp_does_not_change(monkeypatch, rates, change):
    program = _program(rates, change, [*MINERAL])
    monkeypatch.setattr(rosenbrock._Integration, '_halves', None)
    y, work = _integrate(program, _column(MINERAL))
    _without(monkeypatch)
    plain, reference = _integrate(program, _column(MINERAL))
    assert y.tobytes() == plain.tobytes() and work == reference


@pytest.mark.usefixtures('older_checks_alone')
def test_solver_statistics_of_a_model(monkeypatch):
    def solve():
        model = Batch(0.3, 0.3, ode_method='batched_stiff', reaction_backend='numpy')
        for name, value in MINERAL.items():
            model.add_species(name, value)
        model.constants.update({name: CONSTANTS[name] for name in ('k', 'kd', 'K', 'u', 'v')})
        model.rates.update(PAIR)
        model.dcdt.update(CHANGE)
        model.solve(verbose=False)
        return model.reaction_solver_stats

    stats = solve()
    _without(monkeypatch)
    plain = solve()
    assert stats.node_attempts == stats.node_accepted + stats.node_rejected
    assert stats.jac_node_evals > stats.node_accepted
    assert stats.lu_node_factors > stats.node_attempts
    assert stats.node_attempts < plain.node_attempts


@pytest.mark.parametrize('backend', ['numpy', 'compiled'])
def test_exhausted_curved_check_still_runs_late_start(backend):
    if backend == 'compiled':
        pytest.importorskip('numba')
    z = 0.17076979808927165
    model = Batch(0.3, 0.3, ode_method='batched_stiff', reaction_backend=backend, ode_max_substeps=100)
    for name, value in dict(Fe=1.44, S=1.0, M=0.48, Z=0.0, P=0.0).items():
        model.add_species(name, value)
    model.constants.update(k=2.2e6, kd=1.34e4, K=1.0, u=0.43, v=1.28, z=z)
    model.rates.update(PAIR | dict(G='100 * (Z - z)'))
    model.dcdt.update(CHANGE | dict(Z='1', P='G'))
    model.solve(verbose=False)
    stats = model.reaction_solver_stats
    assert stats.last_backend == backend
    assert stats.node_crossing_unresolved > 0
    assert model.species['P']['concentration'][0, -1] == pytest.approx(50.0 * (0.3 - z) ** 2, abs=1e-3)


@pytest.mark.parametrize('size', [1, 8])
def test_compiled_solver_takes_the_same_steps(size):
    pytest.importorskip('numba')
    scale = np.linspace(0.8, 1.2, size)
    ends, stats = [], []
    for backend in ('numpy', 'compiled'):
        model = Batch(0.6, 0.3, N=size, ode_method='batched_stiff', reaction_backend=backend)
        for name, value in dict(Fe=scale, S=(1.0 + 1e-6) / scale, M=0.2 * scale, Cd=0.1 * scale, U=0.0 * scale).items():
            model.add_species(name, value)
        model.constants.update({name: CONSTANTS[name] for name in ('k', 'kd', 'K', 'u', 'v')})
        model.rates.update(PAIR | dict(Q='R * Cd / Fe'))
        model.dcdt.update(CHANGE | dict(Cd='-Q', U='Q'))
        model.solve(verbose=False)
        assert model.reaction_solver_stats.last_backend == backend
        ends.append(np.array([model.species[name]['concentration'][:, -1] for name in model.species]))
        stats.append(model.reaction_solver_stats)
    np.testing.assert_allclose(ends[1], ends[0], rtol=1e-9, atol=1e-12)
    for count in COUNTS:
        assert getattr(stats[0], count) == getattr(stats[1], count)


def _half(backend, limit):
    model = Batch(0.3, 0.3, ode_method='batched_stiff', reaction_backend=backend, ode_max_substeps=limit)
    for name, value in dict(Fe=1.44, S=1.0, M=0.48).items():
        model.add_species(name, value)
    model.constants.update(k=2.2e6, kd=1.34e4, K=1.0, u=0.43, v=1.28)
    model.rates.update(PAIR)
    model.dcdt.update(CHANGE)
    model.solve(verbose=False)
    stats = model.reaction_solver_stats
    assert stats.last_backend == backend
    return stats.node_attempts, stats.jac_node_evals, stats.node_crossing_unresolved


def test_check_stops_after_half_of_the_attempts_in_both_solvers():
    pytest.importorskip('numba')
    # The check rejects the step after 50 and after 52 attempts. The first retry needs a limit above 100.
    counts = [_half('numpy', limit) for limit in (100, 101, 104, 105)]
    assert counts == [_half('compiled', limit) for limit in (100, 101, 104, 105)]
    assert counts[0] != counts[1] == counts[2] != counts[3]
    assert all(unresolved > 0 for _, _, unresolved in counts) and _half('numpy', 1000)[2] == 0


def test_compiled_source_changes_only_with_a_curved_clamp():
    linear = _program(dict(R='k * (Fe - K)'), dict(Fe='u - R', S='-R', M='R'), [*MINERAL])
    curved = _program(PAIR, CHANGE, [*MINERAL])
    assert '_CURVED' not in reaction_lowering.lower(linear).source and not reaction_lowering.lower(linear).curved
    assert '_CURVED = (0, 1)' in reaction_lowering.lower(curved).source and reaction_lowering.lower(curved).curved
    assert '_hidden' not in _ros3_numba.crossing_driver()
