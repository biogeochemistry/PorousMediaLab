"""A node on the threshold of a switch with the compiled backend. NumPy goes on where the first pass fails, with ramps.

Compilation is the cost of these tests. So they use one model, and each node is another case of it.
"""

from contextlib import suppress

import numpy as np
import pytest

from porousmedialab import Batch, _ros3_numba, reaction_backend, reaction_lowering, rosenbrock
from porousmedialab._switches import FIRST
from porousmedialab.desolver import ODESolverError, ReactionBackendWarning
from tests.test_curved_clamp import _program
from tests.test_switch_ramp import unit

pytest.importorskip('numba')
pytestmark = pytest.mark.filterwarnings('ignore::RuntimeWarning')

RATES = {'r': 'ka * X * Z - 10 * Y', 'V': 'A / (1e-7 + A)', 'E': 'e * (Q > 1)', 'S': 'g * (Q > L)'}
DCDT = {'X': '1 - r', 'Z': '-0.5 - r', 'Y': 'r', 'A': 'F - V', 'Q': 'q - E - S', 'P': 'E', 'T': 'S', 'W': '-V'}
LIMIT = 40  # attempts in a pass
# The names are the passes of NumPy after the first one: S strict, P plain, L last. In the cells with small letters, the
# first pass has not passed a threshold three times.
CELLS = {
    'on no threshold': (dict(ka=0.0, e=0.813, g=0.0, F=0.0, L=1.0, q=0.121), dict(Q=5.0)),
    'below the threshold': (dict(ka=0.0, e=0.183, g=0.0, F=0.0, L=1.3, q=0.0459), dict(Q=0.5)),
    'S': (dict(ka=0.0, e=1.06, g=1.22, F=0.0, L=1.3, q=0.595), dict(A=1e-14)),
    'p': (dict(ka=36.5, e=0.543, g=0.0, F=0.889, L=2.0, q=0.0), dict(Z=0.0, A=0.5, Q=0.9, W=0.1)),
    'pp': (dict(ka=0.0, e=1.14, g=5.53, F=0.591, L=1.3, q=0.0), dict(A=0.5, Q=5.0)),
    'ppp': (dict(ka=93.6, e=7.98, g=0.0, F=0.0, L=2.0, q=1.78), dict(Z=0.0, Q=5.0, W=0.1)),
    'SPPP': (dict(ka=0.0, e=0.171, g=8.72, F=0.0, L=1.0, q=0.0545), dict(A=1e-14, Q=5.0, W=3.0)),
    'SPPL': (dict(ka=48.3, e=0.486, g=0.91, F=0.0, L=2.0, q=0.278), dict(Z=0.0, A=1e-14, W=3.0)),
    'SPPPL': (dict(ka=64.9, e=0.337, g=2.83, F=0.0, L=2.0, q=0.223), dict(Z=0.0, A=1e-14, W=3.0)),
    'over one threshold': (dict(ka=0.0, e=0.1, g=0.5, F=0.0, L=1.3, q=0.0), dict(Q=1.5)),
    'without the floor': (dict(ka=0.0, e=0.213, g=0.837, F=1.1, L=1.0000000000001, q=0.134), dict(A=1e-14, Q=0.9)),
}
# These cells make the strict pass too, and NumPy does not: the compiled first pass does not count the thresholds.
EXTRA = {'p', 'pp', 'ppp', 'without the floor'}


def build(names, backend='compiled', cells=None, limit=LIMIT, **options):
    """A model of these cells."""
    cells = [(cells or CELLS)[name] for name in names]
    model = Batch(1.0, 1.0, N=len(cells), ode_method='batched_stiff', reaction_backend=backend, streaming=True,
                  non_negative_rates=False, ode_max_substeps=limit, **options)
    start = {'X': 1.0, 'Z': 1.0, 'Y': 0.0, 'A': 0.0, 'Q': 1.0, 'P': 0.0, 'T': 0.0, 'W': 0.01}
    for name, value in start.items():
        model.add_species(name, init_conc=np.array([cell[1].get(name, value) for cell in cells]))
    model.constants.update({name: np.array([cell[0][name] for cell in cells]) for name in cells[0][0]})
    model.rates.update(RATES)
    model.dcdt.update(DCDT)
    return model


def solve(names, backend='compiled', *args, **options):
    """Solve one call of these cells, and return their states and the statistics."""
    model = build(names, backend, *args, **options)
    stats = model.step(1.0).reaction_solver_stats
    assert (stats.last_backend, stats.last_backend_fallback) == (backend, None)
    return np.array([model.profiles[name] for name in model.species]), stats


def text(error):
    """An error message without its numbers: their last digits are those of the backend."""
    return str(error).partition(', t=')[0]


def work(stats):
    return np.array([stats.node_attempts, stats.node_rejected, stats.node_repeated, stats.node_positivity_rejected,
                     stats.node_crossing_unresolved])


@pytest.mark.parametrize('name', CELLS)
def test_a_node_gets_the_answer_of_numpy(name):
    y, stats = solve([name])
    expected, other = solve([name], 'numpy')
    assert np.all(np.abs(y - expected) < 0.01 * unit(expected))
    extra = LIMIT * (name in EXTRA)
    assert stats.node_attempts == other.node_attempts + extra
    assert stats.node_repeated == other.node_repeated + (name in EXTRA)
    assert stats.max_node_attempts == stats.node_attempts


@pytest.mark.parametrize('tries', [200, 5])
def test_a_node_does_not_change_its_neighbours(tries, monkeypatch):
    monkeypatch.setattr(rosenbrock, '_END_TRIES', tries)  # NumPy gives up the end test later or sooner
    both, stats = solve(CELLS)
    alone = [solve([name]) for name in CELLS]
    assert np.array_equal(both, np.hstack([y for y, _ in alone]))
    assert np.array_equal(work(stats), sum(work(other) for _, other in alone))
    assert stats.max_node_attempts == max(other.max_node_attempts for _, other in alone)


def test_threads_do_not_change_the_bits():
    one, stats = solve(CELLS)
    two, other = solve(CELLS, reaction_threads=2)
    assert np.array_equal(one, two)
    assert np.array_equal(work(stats), work(other))


def test_a_first_pass_that_succeeds_keeps_its_bits(monkeypatch):
    names = ['on no threshold', 'below the threshold', 'over one threshold']
    y, _ = solve([*names, 'S'])
    monkeypatch.setattr(rosenbrock, '_RAMPS', False)
    expected, stats = solve(names)
    assert np.array_equal(y[:, :3], expected)
    assert stats.node_attempts > 10 and not stats.node_repeated


# This cell fails in each pass, with and without the 'clip' floor.
STOPS = {**CELLS, 'stops': (dict(ka=70.8, e=0.1699, g=0.0, F=1.24, L=2.0, q=0.63 * 0.1699),
                            dict(Y=0.1, A=1e-14, Q=0.99932, P=2.0, W=0.1))}


def test_the_error_names_the_node_of_the_model():
    errors = []
    for backend in ('compiled', 'numpy'):
        with pytest.raises(ODESolverError, match='attempt_limit at node 2') as error:
            solve(['S', 'on no threshold', 'stops'], backend, STOPS)
        errors.append(text(error.value))
    assert errors[0] == errors[1]


def test_the_largest_number_of_attempts(monkeypatch):
    largest, integrate = [], rosenbrock.integrate

    def spy(*args, counts, **options):
        try:
            return integrate(*args, counts=counts, **options)
        finally:
            largest.append(counts.max_node_attempts)

    monkeypatch.setattr(rosenbrock, 'integrate', spy)
    with pytest.raises(ODESolverError, match='attempt_limit'):
        solve(['stops'], cells=STOPS, limit=52)
    assert largest == [52 * 10, 52 * 6]  # with the 'clip' floor, without


def test_a_call_that_fails_counts_its_restarts_only(monkeypatch):
    names = ['S', 'on no threshold']
    expected, other = solve(names, 'numpy')
    integrate, discarded = rosenbrock.integrate, []

    def fail(*args, counts, first=None, **options):
        done = integrate(*args, counts=counts, first=first, **options)
        if first is None:
            return done
        discarded.append((counts.node_attempts, counts.node_repeated))
        raise rosenbrock.SingularTangent(0, 0, 0)

    monkeypatch.setattr(rosenbrock, 'integrate', fail)
    model = build(names)
    with pytest.warns(ReactionBackendWarning, match='Using NumPy ROS3'):
        stats = model.step(1.0).reaction_solver_stats
    [(attempts, repeated)] = discarded
    assert attempts and repeated
    assert np.array_equal([model.profiles[name] for name in model.species], expected)
    assert np.array_equal(work(stats), work(other) + [0, 0, repeated, 0, 0])
    assert stats.max_node_attempts == other.max_node_attempts


@pytest.fixture
def first_passes(monkeypatch):
    """What NumPy and the compiled code know at the end of a first pass that fails in a call of one node."""
    compiled, numpy, describe, in_order = [], [], reaction_backend._first_pass, rosenbrock._Integration._in_order

    def see(*args):
        compiled.append(describe(*args))
        return compiled[-1]

    def end(self, failed, errors):
        if self.ramps.order.at[0] == FIRST and self.repeat_lower is not None:
            tests = np.array([self.end_tries, self.curvature_rejects, self.crossing_rejects[2]])
            numpy.append(rosenbrock.FirstPass(failed, dict(errors), tests, self.tries.copy(),
                                              self.positivity_rejected.copy()))
        return in_order(self, failed, errors)

    monkeypatch.setattr(reaction_backend, '_first_pass', see)
    monkeypatch.setattr(rosenbrock._Integration, '_in_order', end)
    return compiled, numpy


def test_the_compiled_code_tells_how_the_first_pass_ends(first_passes):
    tests = []
    for name in ('S', 'p', 'SPPL', 'without the floor', 'stops'):
        for backend, passes in zip(('compiled', 'numpy'), first_passes):
            passes.clear()
            with suppress(ODESolverError):
                solve([name], backend, STOPS)
        ours, other = first_passes[0][0], first_passes[1][0]
        tests.append(ours.tests[:, 0].tolist())
        assert ours.nodes.tolist() == other.nodes.tolist() == [0]
        assert [text(part) for part in ours.errors[0]] == [text(part) for part in other.errors[0]]
        for field in ('tests', 'tries', 'refused'):
            np.testing.assert_array_equal(getattr(ours, field), getattr(other, field))
    assert tests == [[17, 0, 0], [0, 0, 0], [0, 0, 0], [8, 0, 1], [12, 1, 1]]  # the three tests, rejected steps


def test_each_failure_of_the_first_pass_has_its_reason():
    failures = np.zeros((6, 8), dtype=np.int64)
    failures[:, 0] = range(6)
    first = reaction_backend._first_pass(np.zeros((6, 9), dtype=np.int64), failures, np.zeros((6, 2)), 1.0)
    assert first.nodes.tolist() == [1, 2, 3, 4, 5]
    assert [reason for reason, _ in first.errors.values()] == [
        'nonfinite_initial_state', 'attempt_limit', 'step_underflow', 'nonfinite_base_rhs', 'nonfinite_base_rhs']
    assert isinstance(first.errors[5][1], rosenbrock.SingularTangent)


@pytest.mark.parametrize('name, extra', [('S', 0), ('SPPL', 0), ('pp', 1), ('over one threshold', 1), ('stops', 1)])
def test_numpy_goes_on_after_the_first_pass_of_another_solver(name, extra, first_passes, monkeypatch):
    # The end test ends each pass after five attempts. On a ramp, a node goes on without it after 15.
    monkeypatch.setattr(rosenbrock, '_END_TRIES', 5)
    integrate, runs = rosenbrock.integrate, []

    def twice(*args, counts, **options):
        runs.append(integrate(*args, counts=counts, **options))
        runs.append(integrate(*args, first=first_passes[1][0], **options))
        return runs[0]

    monkeypatch.setattr(rosenbrock, 'integrate', twice)
    solve([name], 'numpy', STOPS, limit=300)
    (y, stats), (other, rest) = runs
    tries = first_passes[1][0].tries[0]
    assert np.array_equal(y, other)
    assert rest.node_repeated == stats.node_repeated + extra
    assert rest.node_attempts == stats.node_attempts + (extra - 1) * tries
    assert rest.max_node_attempts == stats.max_node_attempts + extra * tries


def test_numpy_gets_the_arguments_of_its_own_run(monkeypatch):
    calls, integrate, marks = [], rosenbrock.integrate, Batch._reaction_marks
    moved = np.array([[0], [1], [0]], dtype=np.uint8)  # by transport, as in a column

    def spy(program, *args, counts, first=None, **options):
        calls.append((args, options))
        return integrate(program, *args, counts=counts, first=first, **options)

    monkeypatch.setattr(rosenbrock, 'integrate', spy)
    monkeypatch.setattr(Batch, '_reaction_marks', lambda *args: marks(*args) | moved)
    for backend in ('compiled', 'numpy'):
        solve(['S', 'on no threshold'], backend, rtol=2e-3, atol=2e-6)
    np.testing.assert_equal(*calls)


@pytest.mark.parametrize('mode', ['dense', 'sparse'])
@pytest.mark.parametrize('rate, switches', [
    ('k * A / (1 + A)', False), ('k * where(A > 1, A, 0)', True), ('k * (A > 2) * where(A > 1, A - 1, 0)', True)])
def test_only_a_model_with_switches_gets_another_kernel(rate, switches, mode, monkeypatch):
    lowering = reaction_lowering.lower(_program({'R': rate}, {'A': '-R'}, ['A'], constants={'k': 1.0}))
    assert lowering.crossings == ('A - 1' in rate)
    monkeypatch.setattr(reaction_backend, '_STAGE_LU', mode)
    source = reaction_backend._selected_source(lowering)
    monkeypatch.setattr(rosenbrock, '_RAMPS', False)
    old = reaction_backend._selected_source(lowering)
    assert source == (_ros3_numba.switch_driver(old) if switches else old)


def test_the_kernel_must_have_one_place_where_a_node_starts_over():
    with pytest.raises(RuntimeError, match='start over'):
        _ros3_numba.switch_driver('')
