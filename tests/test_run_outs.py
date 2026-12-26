"""Fixed-step solvers when a 'clip' species runs out inside a step."""

import warnings

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from porousmedialab import Batch, Column, desolver

EXPLICIT = pytest.mark.parametrize('method', ('rk4', 'butcher5'))
CALLS = {'rk4': 4, 'butcher5': 6}
MONOD = 'A / (1e-6 + A)'


def _batch(method, species, rates, dcdt, *, steps=1, dt=0.1, constants=(), **options):
    model = Batch(tend=steps * dt, dt=dt, ode_method=method, **options)
    for name, value in species.items():
        model.add_species(name, value)
    model.constants.update(constants)
    model.rates.update(rates)
    model.dcdt.update(dcdt)
    return model


def _end(model, name):
    return model.species[name]['concentration'][:, -1]


def _solve(model):
    model.solve(verbose=False)
    return model


def _front(method, dt, Km):
    model = Column(2, 0.1, 1.0, dt, ode_method=method)
    model.add_species(1, 'O2', 1.0, 0.0, 0.2, 'dirichlet', 0.0, 'flux')
    model.add_species(1, 'P', 0.0, 0.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    model.add_species(1, 'X', 0.0, 0.01, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    model.constants['Km'] = Km
    model.rates.update(R='O2 / (Km + O2)', G='4 * X')
    model.dcdt.update(O2='-R', P='R', X='G')
    return _solve(model)


@EXPLICIT
def test_front_gives_the_product_of_the_adaptive_solver(method):
    expected = _end(_front('batched_stiff', 0.05, 1e-5), 'P')
    model = _front(method, 0.05, 1e-5)
    assert_allclose(_end(model, 'P'), expected, rtol=0, atol=2e-3 * expected.max())
    assert_allclose(_end(model, 'X'), 0.01 * np.exp(4), rtol=5e-3)
    balance = model.mass_balance()
    assert balance.closes() and balance['O2'].clamp == 0 and model.clamp_count.total == 0


@pytest.fixture
def calls(monkeypatch):
    evaluate, counted = desolver._k_loop, []
    monkeypatch.setattr(desolver, '_k_loop', lambda *args, **kwargs: counted.append(1) or evaluate(*args, **kwargs))
    return counted


@EXPLICIT
@pytest.mark.parametrize('initial', (0.003, 0.02, 0.06, 0.095))
def test_one_run_out_turns_over_what_was_there(method, initial, calls):
    model = _batch(method, dict(A=initial, P=0.0), dict(R=MONOD), dict(A='-R', P='R'))
    model.integrate_one_timestep(1)
    assert len(calls) == 3 * CALLS[method]
    assert _end(model, 'A') == 0
    assert_allclose(_end(model, 'P'), initial, rtol=1e-12)


@EXPLICIT
def test_a_supply_costs_one_more_run(method, calls):
    model = _batch(method, dict(A=0.03, P=0.0), dict(R=MONOD), dict(A='0.3 - R', P='R'))
    model.integrate_one_timestep(1)
    assert len(calls) == 4 * CALLS[method]
    calls.clear()  # Both start at 0, so no run up to a run-out. After the first one 2 runs, after the second one 3.
    model = _batch(method, dict(A=0.0, B=0.0), dict(R=MONOD, W='B / (1e-6 + B)'), dict(A='0.3 - R', B='0.2 - W'))
    model.integrate_one_timestep(1)
    assert len(calls) == 6 * CALLS[method]


@EXPLICIT
def test_new_runs_read_no_clip_species_below_zero(method, monkeypatch):
    evaluate, lowest = desolver._k_loop, []

    def observe(conc, *args, **kwargs):
        lowest.append(min(conc['A'].min(), conc['B'].min()))
        return evaluate(conc, *args, **kwargs)

    monkeypatch.setattr(desolver, '_k_loop', observe)
    model = _batch(method, dict(A=0.03, B=0.05, P=0.0), dict(R=MONOD, W='4 * B / (0.02 + B)'),
                   dict(A='-R', B='-W', P='W'))
    model.integrate_one_timestep(1)
    assert min(lowest[CALLS[method]:]) >= 0 > min(lowest[:CALLS[method]])


@EXPLICIT
def test_supply_is_used_up_after_the_run_out(method):
    supply = np.linspace(0.1, 0.7, 7)
    model = _solve(_batch(method, dict(A=0.06, P=0.0), dict(R=MONOD), dict(A='supply - R', P='R'), steps=10, N=7,
                          constants=dict(supply=supply)))
    assert_array_equal(_end(model, 'A'), 0)
    assert_allclose(_end(model, 'P'), 0.06 + supply, rtol=1e-5)
    assert model.clamp_count.total == 0


@EXPLICIT
def test_other_species_keep_their_course_across_the_run_out(method):
    model = _solve(_batch(method, dict(A=0.04, B=1.0, P=0.0, E=1.0, Q=0.0),
                          dict(R='A / (1e-9 + A)', W='6 * B', V='100 * P * P * E'),
                          dict(A='-R', B='-W', P='R', E='-V', Q='V')))
    # P = t up to the run-out at 0.04, then it stays at 0.04.
    turnover = 1 - np.exp(-100 * (0.04**3 / 3 + 0.06 * 0.04**2))
    assert_allclose(_end(model, 'B'), np.exp(-0.6), rtol=1e-3)
    assert_allclose(_end(model, 'Q'), turnover, rtol=2e-2)


@EXPLICIT
@pytest.mark.parametrize('supply', (0.0, 0.5), ids=('no supply', 'supply'))
@pytest.mark.parametrize('ramp', (0, 30, 300))
def test_an_unrelated_species_does_not_notice_a_run_out(method, ramp, supply):
    # With a ramp the run-out comes earlier or later than the mean rate of the step says.
    initial = np.linspace(0.01, 0.3, 30)
    model = _solve(_batch(method, dict(A=initial, P=0.0, X=1.0), dict(R=f'(1 + ramp * TIME) * {MONOD}', G='6 * X'),
                          dict(A='supply - R', P='R', X='G'), N=30, constants=dict(ramp=ramp, supply=supply)))
    ran_out = _end(model, 'A') < 1e-6
    assert ran_out.sum() >= 4 and model.clamp_count.total == 0
    assert_allclose(_end(model, 'X'), np.exp(0.6), rtol=1e-2)
    assert_allclose(_end(model, 'P')[ran_out], (initial + 0.1 * supply)[ran_out], rtol=1e-4)


@EXPLICIT
def test_two_run_outs_leave_an_unrelated_species_alone(method):
    model = _solve(_batch(method, dict(A=0.03, B=0.07, X=1.0), dict(R=MONOD, W='B / (1e-6 + B)', G='4 * X'),
                          dict(A='-R', B='-W', X='G')))
    assert _end(model, 'A') == _end(model, 'B') == 0
    assert_allclose(_end(model, 'X'), np.exp(0.4), rtol=1e-3)


@EXPLICIT
@pytest.mark.parametrize('order', ('ABPQ', 'BAPQ'))
def test_a_species_can_be_supplied_only_by_another_one_that_ran_out(method, order):
    species = dict(A=0.012, B=0.007, P=0.0, Q=0.0)
    model = _solve(_batch(method, {name: species[name] for name in order}, dict(R=MONOD, W='3 * B / (1e-6 + B)'),
                          dict(A='0.6 - R', B='0.6 * R - W', P='R', Q='W')))
    assert _end(model, 'A') == _end(model, 'B') == 0
    assert_allclose([_end(model, 'P')[0], _end(model, 'Q')[0]], [0.072, 0.007 + 0.6 * 0.072], rtol=1e-3)


@EXPLICIT
@pytest.mark.parametrize('order', ('ABCP', 'CBAP', 'BCAP'))
def test_a_chain_of_used_up_species_in_any_order(method, order):
    species = dict(A=0.001, B=0.0005, C=0.00025, P=0.0)
    model = _solve(_batch(method, {name: species[name] for name in order},
                          {f'R{name}': f'{name} / (1e-10 + {name})' for name in 'ABC'},
                          dict(A='0.99 - RA', B='0.99 * RA - RB', C='0.99 * RB - RC', P='RC'), dt=1.0))
    assert_allclose(_end(model, 'P'), 0.00025 + 0.99 * (0.0005 + 0.99 * (0.001 + 0.99)), rtol=1e-6)


@EXPLICIT
def test_a_reaction_of_two_used_up_species_goes_on(method):
    pair = '2 * A / (1e-6 + A) * B / (1e-6 + B)'
    model = _solve(_batch(method, dict(A=0.05, B=0.05, P=0.0, Q=0.0), dict(R=pair, W='B / (1e-6 + B)'),
                          dict(A='0.3 - R', B='0.6 - R - W', P='R', Q='W'), steps=10))
    assert_allclose([_end(model, 'P')[0], _end(model, 'Q')[0]], [0.35, 0.3], rtol=1e-4)
    model = _solve(_batch(method, dict(A=0.0, B=0.0, P=0.0, Q=0.0), dict(R=pair, W='0.632 * B / (1e-6 + B)'),
                          dict(A='0.381 - R', B='0.631 - R - W', P='R', Q='W')))
    assert_allclose([_end(model, 'P')[0], _end(model, 'Q')[0]], [0.0381, 0.025], rtol=1e-4)
    # B has the smaller supply here, so A is left over.
    model = _solve(_batch(method, dict(A=0.0, B=0.0, P=0.0), dict(R=pair),
                          dict(A='0.5 - R', B='0.3 - R', P='R'), steps=3))
    assert_allclose([_end(model, name)[0] for name in 'ABP'], [0.06, 0, 0.09], rtol=0, atol=2e-3)
    assert model.clamp_count.max_correction < 1e-15


@EXPLICIT
def test_a_stock_does_not_last_for_a_reaction_of_two_species(method):
    # A runs out later than its first rate says. The rest of the step is long, and B needs A.
    species = dict(A=0.0852, B=0.0, P=0.0, Q=0.0)
    rates = dict(R='7.612 * A / (1e-6 + A) * exp(-39.3 * TIME)', W='5 * A / (1e-6 + A) * B / (1e-6 + B)')
    dcdt = dict(A='-R - W', B='0.473 - W', P='R', Q='W')
    expected = _solve(_batch('batched_stiff', species, rates, dcdt, rtol=1e-8, atol=1e-12))
    assert_allclose(_end(_solve(_batch(method, species, rates, dcdt)), 'Q'), _end(expected, 'Q'), rtol=0, atol=0.01)


@EXPLICIT
def test_a_species_with_a_sink_that_ignores_it_hides_nothing(method):
    model = _solve(_batch(method, dict(A=0.03, S=0.01, P=0.0), dict(R=MONOD, W='0.5'),
                          dict(A='0.3 - R', S='-W - 0.1 * R', P='R')))
    assert _end(model, 'A') == 0
    assert_allclose(_end(model, 'P'), 0.06, rtol=1e-3)
    assert_allclose(model.species['S']['rates'][:, 1], -0.5 - 0.1 * 0.6, rtol=1e-3)
    assert_allclose(model.mass_balance()['S'].clamp, 0.056 - 0.01, rtol=1e-3)  # The loss to W is still too large.


@EXPLICIT
def test_two_supplied_species_do_not_limit_each_other(method):
    model = Column(1, 0.1, 1, 0.1, ode_method=method)
    for name in 'AB':
        model.add_species(1, name, 1.0, 0.0, 0.0, 'dirichlet', 0.0, 'flux')
    for name in 'PQ':
        model.add_species(1, name, 0.0, 0.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    model.rates.update(R=MONOD, W='B / (1e-6 + B)')
    model.dcdt.update(A='0.7 - R', B='0.7 - W', P='R', Q='W')
    _solve(model)
    for name in 'PQ':
        assert_allclose(_end(model, name)[1:], 0.7, rtol=1e-2)


@EXPLICIT
def test_no_reaction_runs_backwards_or_faster_than_it_can(method):
    model = _solve(_batch(method, dict(A=0.01, B=0.01, P=0.0, Q=0.0, S=0.0),
                          dict(R=MONOD, W='B / (1e-6 + B)', V='1e-4 / (1e-4 + A) * 1e-4 / (1e-4 + B)'),
                          dict(A='0.8 - R', B='0.8 - W', P='R', Q='W', S='V'), steps=3))
    assert model.estimated_rates['V'].min() >= 0
    assert max(model.estimated_rates[rate].max() for rate in 'RW') <= 1 + 1e-9
    assert_allclose(_end(model, 'A') + _end(model, 'P'), 0.01 + 0.3 * 0.8, rtol=1e-12)


@EXPLICIT
@pytest.mark.parametrize('species, rates, dcdt', [
    (dict(A=0.0142, B=0.0809, P=0.0, Q=0.0), dict(R=MONOD, W='2.17 * B / (0.0224 + B)'),
     dict(A='0.376 - R', B='0.307 - W')),
    (dict(A=0.114, B=0.0885, P=0.0, Q=0.0), dict(R=f'(1 + 145 * TIME) * {MONOD}', W='8.1 * B / (1e-5 + B)'),
     dict(A='0.568 - R', B='0.648 * R - W')),
    (dict(A=0.0304, B=0.113, P=0.0, Q=0.0),
     dict(R=f'4.64 * {MONOD} * exp(-32.4 * TIME) * B / (0.02 + B)', W='1.06 * B / (1e-6 + B)'),
     dict(A='0.236 - R', B='-W - 0.3 * R')),
    (dict(B=0.0, A=0.0, P=0.0, Q=0.0), dict(R=MONOD, W='2.73 * B / (0.0015 + B)'),
     dict(A='0.252 - R', B='0.00116 + 1.55 * R - W')),
], ids=('supply above the rate at the trace', 'the other species runs out first', 'the sink fades',
        'supplier listed last'))
def test_products_of_two_run_outs_match_the_adaptive_solver(method, species, rates, dcdt):
    dcdt = dict(dcdt, P='R', Q='W')
    expected = _solve(_batch('batched_stiff', species, rates, dcdt, rtol=1e-8, atol=1e-12))
    model = _solve(_batch(method, species, rates, dcdt))
    largest = max(_end(expected, name)[0] for name in species)
    for name in species:
        assert_allclose(_end(model, name), _end(expected, name), rtol=0, atol=0.01 * largest)


@EXPLICIT
def test_a_signed_rate_can_change_its_sign(method):
    model = _solve(_batch(method, dict(A=0.03, P=0.0, S=1.0), dict(R=MONOD, V=f'0.05 - {MONOD}'),
                          dict(A='0.5 - R', P='R', S='V'), non_negative_rates=False))
    assert_allclose([_end(model, 'P')[0], _end(model, 'S')[0]], [0.08, 1.005 - 0.08], rtol=1e-3)


@EXPLICIT
def test_a_run_that_overshoots_the_run_out_is_not_used(method):
    model = _solve(_batch(
        method, dict(A=0.0806, B=0.0896, X=1.0),
        dict(R=f'3.73 * {MONOD} * B / (0.05 + B)', W='0.762 * B / (0.0822 + B)', G='6 * X'),
        dict(A='0.561 - R', B='0.363 - W - 0.593 * R', X='G')))
    assert_allclose(_end(model, 'X'), np.exp(0.6), rtol=1e-2)


@EXPLICIT
def test_a_run_counts_only_for_the_time_it_covers(method):
    # The sink fades, so the run-out comes earlier than the first run says.
    model = _solve(_batch(method, dict(A=0.8, P=0.0, T=0.0),
                          dict(R='2 * (1 - TIME) * A * A / (1e-12 + A * A)', J='TIME**3'),
                          dict(A='-R', P='R', T='J'), dt=1.0))
    assert_allclose(_end(model, 'P'), 0.8, rtol=1e-12)
    assert_allclose(_end(model, 'T'), 0.25, rtol=0.05)


@EXPLICIT
def test_a_trace_is_three_percent_of_the_supply(method):
    def product(species, rates, dcdt):
        return _end(_solve(_batch(method, dict(species, P=0.0), rates, dcdt, dt=1.0)), 'P')[0]

    # Here the sink is too slow at the trace, so its rate there is what the product shows.
    sink = dict(R='A / (0.04 + A)')
    assert_allclose(product(dict(A=0.0), sink, dict(A='0.2 - R', P='R')), 0.006 / 0.046, rtol=1e-9)
    short = 0.006 * 0.99 * 0.4  # the first run ends just before D runs out at 0.4
    assert_allclose(product(dict(A=0.0, D=0.4), dict(sink, W='where(D != 0, 1.0, 0.0)', V='R * W'),
                            dict(A='0.2 - R', D='-W', P='V')), 0.4 * short / (0.04 + short), rtol=1e-9)


@EXPLICIT
def test_supply_of_a_species_that_starts_at_zero_is_used_up(method):
    model = _solve(_batch(method, dict(A=0.0, B=0.0, D=0.05, P=0.0, Q=0.0),
                          dict(R=f'2 * {MONOD}', W='2 * B / (1e-6 + B)', V='D / (1e-6 + D)'),
                          dict(A='0.5 - R', B='0.4 * R - W', D='-V', P='R', Q='W')))
    assert [_end(model, name)[0] for name in 'ABD'] == [0, 0, 0] and model.clamp_count.total == 0
    assert_allclose([_end(model, 'P')[0], _end(model, 'Q')[0]], [0.05, 0.02], rtol=1e-6)


@EXPLICIT
def test_a_rising_species_below_zero_has_not_run_out(method, calls):
    model = _batch(method, dict(A=0.03, D=-0.05, P=0.0), dict(R=MONOD), dict(A='-R', D='0.3', P='R'))
    model.integrate_one_timestep(1)
    assert len(calls) == 3 * CALLS[method]
    assert_allclose(model.species['D']['rates'][0, 1], 0.3, rtol=1e-12)
    assert_allclose(_end(model, 'P'), 0.03, rtol=1e-12)


@EXPLICIT
def test_a_species_that_is_only_named_ph_can_run_out(method):
    model = _solve(_batch(method, dict(pH=0.06, P=0.0), dict(R='pH / (1e-6 + pH)'), dict(pH='-R', P='R')))
    assert_allclose(_end(model, 'P'), 0.06, rtol=1e-12)


@EXPLICIT
def test_two_reactions_share_what_was_there(method):
    species, rates = dict(A=1.0, P=0.0, Q=0.0), dict(R='40 * A', W='10 * A / (0.5 + A)')
    dcdt = dict(A='-R - W', P='R', Q='W')
    expected = _solve(_batch('batched_stiff', species, rates, dcdt, rtol=1e-8, atol=1e-12))
    model = _solve(_batch(method, species, rates, dcdt))
    assert_allclose(_end(model, 'P'), _end(expected, 'P'), rtol=0.2)


@EXPLICIT
def test_other_species_and_ph_are_read_as_they_are(method):
    model = _batch(method, dict(A=0.06, X=-0.5, P=0.0, Q=0.0, S=0.0, HA=1e-9, Am=1e-9, Cl=2.0),
                   dict(R=MONOD, W=f'{MONOD} * (1 + X)', V=f'{MONOD} * 10**(-pH)'),
                   dict(A='-R - W - V', P='R', Q='W', S='V'))
    model.species['X']['negative_policy'] = 'allow'
    model.add_acid(['HA', 'Am'], [4.0])
    model.add_ion('Cl', -1)
    _solve(model)
    assert model.species['pH']['concentration'][0, 0] < -0.3
    assert _end(model, 'A') == 0
    assert_allclose([_end(model, 'Q')[0], _end(model, 'S')[0]], _end(model, 'P')[0] * np.array([0.5, 2.0]), rtol=1e-6)


@EXPLICIT
def test_fast_mineral_releases_what_was_there(method):
    # The dissolution alone is far outside the stability region of both solvers.
    model = _solve(_batch(method, dict(Ca=0.5, M=0.051, S=0.0),
                          dict(sink='Ca / (Ca + 1e-9)', dissolve='1e8 * M * (0.5 - Ca)'),
                          dict(Ca='dissolve - sink', M='-dissolve', S='sink')))
    assert _end(model, 'M') == 0
    assert_allclose([_end(model, 'Ca')[0], _end(model, 'S')[0]], [0.451, 0.1], rtol=1e-6)


@EXPLICIT
def test_all_species_of_a_node_run_out(method):
    model = _solve(_batch(
        method, dict(A=0.02, B=0.05, D=0.07, P=0.0), dict(R=MONOD, W='2 * B / (1e-6 + B)', V='D / (1e-6 + D)'),
        dict(A='-R', B='-W', D='-V', P='R + 10 * W + 100 * V')))
    assert [_end(model, name)[0] for name in 'ABD'] == [0, 0, 0]
    assert_allclose(_end(model, 'P'), 0.02 + 0.5 + 7, rtol=1e-12)


@EXPLICIT
def test_smaller_dt_reduces_the_error(method):
    def error(dt):
        steps = round(1.2 / dt)
        model = _solve(_batch(method, dict(A=0.5, P=0.0, Q=0.0), dict(R=MONOD, W='0.5 * A / (0.02 + A)'),
                              dict(A='0.4 - R - W', P='R', Q='W'), steps=steps, dt=dt))
        return abs(_end(model, 'Q')[0] - expected)

    expected = _end(_solve(_batch(
        'batched_stiff', dict(A=0.5, P=0.0, Q=0.0), dict(R=MONOD, W='0.5 * A / (0.02 + A)'),
        dict(A='0.4 - R - W', P='R', Q='W'), steps=12, rtol=1e-8, atol=1e-12)), 'Q')[0]
    assert error(0.025) < 0.6 * error(0.1)


def _cases(method, **options):
    """Models with a run-out in which the rates read something else than plain species."""
    cases = {
        'functions and earlier rates': _batch(
            method, dict(A=0.31, B=0.3, P=0.0, Q=0.0),
            dict(R='lim', T='0.5 * R * B / (1e-5 + B)', U='0.4 * 1e-3 / (1e-3 + A) * B / (1e-5 + B)'),
            dict(A='-R', B='-T - U', P='R + T', Q='U'), steps=5, **options),
        'signed rates': _batch(
            method, dict(A=0.31, B=0.05, P=0.0), dict(R=MONOD, E='2 * (B - P)'),
            dict(A='-R', B='-E', P='R + E'), steps=5, non_negative_rates=False, **options),
        'TIME': _batch(
            method, dict(A=0.2, P=0.0), dict(R=MONOD, S='0.7 * (1 + sin(3 * TIME))'),
            dict(A='S - R', P='R'), steps=10, **options),
    }
    cases['functions and earlier rates'].functions['lim'] = MONOD
    column = Column(1, 0.1, 0.5, 0.05, ode_method=method, **options)
    for name, value in dict(O2=0.3, CO2=1e-3, HCO3=2e-3, CO3=1e-5, Na=2e-3).items():
        column.add_species(1, name, 0.05, value, value, 'dirichlet', 0.0, 'flux')
    column.add_acid(['CO2', 'HCO3', 'CO3'], [6.35, 10.33])
    column.add_ion('Na', 1)
    column.constants.update(k=np.linspace(2, 0.1, 11), Km=np.logspace(-8, -2, 11))
    column.rates['R'] = 'k * O2 / (Km + O2) * (1 + 10**(6 - pH))'
    column.dcdt.update(O2='-R', CO2='1e-3 * R')
    return {**cases, 'pH and constants per node': column}


@EXPLICIT
def test_functions_forcing_and_ph_match_the_adaptive_solver(method):
    expected = _cases('batched_stiff', rtol=1e-8, atol=1e-12)
    for label, model in _cases(method).items():
        reference = _solve(expected[label])
        assert _solve(model).mass_balance().closes()
        assert model.clamp_count.total == 0
        names = [name for name in reference.species if name not in ('TIME', 'pH')]
        largest = max(reference.species[name]['concentration'].max() for name in names)
        for name in names:
            peak = reference.species[name]['concentration'].max()
            assert_allclose(_end(model, name), _end(reference, name), rtol=0, atol=min(4e-3 * largest, 0.05 * peak),
                            err_msg=f'{label}: {name}')


STOICHIOMETRY = {'O2': dict(G=0.7, R=-1, F=-2), 'NO3': dict(N=-0.8, F=1), 'NH4': dict(R=0.1, F=-1), 'P': dict(R=1, N=1)}


def _ladder(method, **options):
    model = Column(1, 0.1, 1, 0.05, ode_method=method, **options)
    for name, top in dict(O2=0.3, NO3=0.1, NH4=0.0).items():
        model.add_species(1, name, 0.05, top, top, 'dirichlet', 0.0, 'flux')
    model.add_species(1, 'P', 0.0, 0.0, 0.0, 'flux', 0.0, 'flux', int_transport=False)
    model.rates.update(G='1 / (1 + P)', R='O2 / (1e-6 + O2)', N='0.6 * NO3 / (1e-5 + NO3) * 1e-4 / (1e-4 + O2)',
                       F='20 * NH4 * O2 / (1e-6 + O2)')
    model.dcdt.update({name: ' + '.join(f'{factor} * {rate}' for rate, factor in rates.items())
                       for name, rates in STOICHIOMETRY.items()})
    return model


@EXPLICIT
@pytest.mark.parametrize('splitting', ('lie', 'strang'))
def test_rates_profiles_and_balance_hold_the_same_reactions(method, splitting):
    model = _solve(_ladder(method, splitting=splitting))
    weights = np.full(model.N, model.dx)
    weights[[0, -1]] /= 2
    balance = model.mass_balance()
    assert balance.closes()
    for name, factors in STOICHIOMETRY.items():
        change = model.dt * model.species[name]['rates'][:, 1:]
        turnover = model.dt * sum(factor * model.estimated_rates[rate][:, :-1] for rate, factor in factors.items())
        assert_allclose(change, turnover, rtol=0, atol=1e-15)
        assert_allclose(balance[name].reaction, weights @ change.sum(axis=1), rtol=1e-12, atol=1e-15)
        assert abs(balance[name].clamp) < 1e-15
    assert_allclose(np.diff(model.P.concentration), model.dt * model.P['rates'][:, 1:], rtol=0, atol=1e-15)

    stream = _ladder(method, splitting=splitting, streaming=True)
    for step in range(1, model.time.size):
        report = stream.step(model.dt)
        for name in STOICHIOMETRY:
            change = model.dt * model.species[name]['rates'][:, step]
            assert_allclose(report.reaction_amounts[name], weights @ change, rtol=1e-12, atol=1e-15)
            assert_array_equal(stream.profiles[name], model.species[name]['concentration'][:, step])
        for rate in model.rates:
            assert_array_equal(stream.estimated_rates[rate][:, 0], model.estimated_rates[rate][:, step - 1])


@EXPLICIT
def test_a_node_does_not_depend_on_its_neighbours(method):
    def model(nodes):
        return _solve(_batch(
            method, dict(A=np.linspace(0.02, 0.6, 7)[nodes], B=0.1, P=0.0),
            dict(R='k * A / (1e-6 + A)', W='0.7 * B / (1e-4 + B)'), dict(A='-R', B='0.3 * R - W', P='R + W'),
            steps=5, N=len(nodes), constants=dict(k=np.linspace(2, 0.5, 7)[nodes])))

    def pair(nodes):  # In the second node C still has a supply when it is used up, so the balance takes one run more.
        return _solve(_batch(
            method, dict(B=0.0, A=0.0, C=0.01, P=0.0),
            dict(R='2 * A / (1e-6 + A) * B / (1e-6 + B)', W='B / (1e-6 + B)', V='C / (1e-6 + C)'),
            dict(B='0.6 - R - W', A='0.3 - R', C='c - V', P='R'), N=len(nodes),
            constants=dict(c=np.array([0, 0.2])[nodes])))

    assert_allclose(_end(pair(np.arange(2)), 'P'), 0.03, rtol=1e-3)
    for node in range(2):
        assert_array_equal(_end(pair(np.arange(2)), 'P')[node], _end(pair(np.array([node])), 'P')[0])
    together = model(np.arange(7))
    for node in range(7):
        alone = model(np.array([node]))
        for name in together.species:
            assert_array_equal(together.species[name]['concentration'][node], alone.species[name]['concentration'][0])


@EXPLICIT
@pytest.mark.parametrize('initial, supply, policy', [
    (0.35, -1.0, 'clip'),  # nothing runs out
    (0.06, -1.0, 'allow'),
    (0.06, -1.0, 'raise'),
    (-0.05, 0.3, 'clip'),  # below 0 at the start, and the step raises it
], ids=('enough', 'allow', 'raise', 'repaid'))
def test_other_steps_are_unchanged_and_cost_nothing(method, initial, supply, policy, calls):
    model = _batch(method, dict(A=initial, P=0.0), dict(R='A / (1 + A)'), dict(A=f'{supply} - 3 * R', P='R'),
                   negative_tol=10.0)
    model.species['A']['negative_policy'] = policy
    expected = desolver.ode_integrate(
        dict(model.profiles), dict(model.dcdt), dict(model.rates), {}, model.dt, solver=method)
    assert (expected[0]['A'][0] < 0) == (initial < 0.35)
    calls.clear()
    model.integrate_one_timestep(1)
    assert len(calls) == CALLS[method]
    committed = np.maximum(expected[0]['A'], 0) if policy == 'clip' else expected[0]['A']
    assert_array_equal(_end(model, 'A'), committed)
    assert_array_equal(_end(model, 'P'), expected[0]['P'])
    assert_array_equal(model.estimated_rates['R'][:, 0], expected[2]['R'])


@EXPLICIT
def test_species_that_transport_made_negative_and_the_step_raises_is_unchanged(method, monkeypatch):
    model = Column(1, 0.05, 0.5, 0.05, ode_method=method)
    model.add_species(1, 'A', 1.0, 1.0, 0.0, 'dirichlet', 0.0, 'flux')
    model.rates['R'] = 'A / (1 + A)'
    model.dcdt['A'] = '0.02 - 0.1 * R'
    follow, lowest = desolver._follow_run_outs, []

    def observe(ordinary, policies, C0, *args, **kwargs):
        result, kept = follow(ordinary, policies, C0, *args, **kwargs)
        assert result is ordinary and kept == 0
        lowest.append(ordinary[0]['A'].min())
        return result, kept

    monkeypatch.setattr(desolver, '_follow_run_outs', observe)
    _solve(model)
    assert len(lowest) == 10 and min(lowest) < -0.1


@EXPLICIT
def test_species_below_zero_at_the_start_drives_no_reaction(method):
    # A / (Km + A) is positive for A below -Km.
    model = _solve(_batch(method, dict(A=-0.01, P=0.0), dict(R='A / (1e-3 + A)'), dict(A='-R', P='R')))
    assert _end(model, 'A') == _end(model, 'P') == model.species['A']['rates'][0, 1] == 0
    assert model.clamp_count.max_correction == 0.01


@EXPLICIT
@pytest.mark.parametrize('species, rates, dcdt, policies', [
    # Without A and B the rates are 0 / 0.
    (dict(A=0.06, B=0.02, P=0.0), dict(R='A / (A + B)', W='B / (A + B)'), dict(A='-R', B='-W', P='R + W'), {}),
    # Without A the second rate takes B below 0. The ordinary step does not.
    # The large number of X has nothing to do with it.
    (dict(A=0.06, B=0.01, P=0.0, X=1e12), dict(R=MONOD, W='0.9 * 1e-3 / (1e-3 + A)'),
     dict(A='-R', B='-W', P='R', X='0'), dict(B='raise')),
    (dict(A=0.06, pH=0.01, P=0.0), dict(R=MONOD, W='0.9 * 1e-3 / (1e-3 + A)'),
     dict(A='-R', pH='-W', P='R'), dict(pH='raise')),
    # Without A the second rate is 1e9 times faster and unstable. The runs with and without A cancel each other.
    (dict(A=0.06, X=1.0, P=0.0), dict(R=MONOD, W='1e5 * X / (1 + 1e9 * A)'), dict(A='W - R', X='-W', P='R'), {}),
], ids=('not finite', 'raise', 'raise, a species with the name pH', 'no digits left'))
def test_a_node_without_a_valid_new_step_keeps_the_ordinary_one(method, species, rates, dcdt, policies):
    model = _batch(method, species, rates, dcdt, N=2)
    for name, policy in policies.items():
        model.species[name]['negative_policy'] = policy
    expected, _, turnover = desolver.ode_integrate(dict(model.profiles), dcdt, rates, {}, model.dt, solver=method)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _solve(model)
        _solve(model)
    messages = [str(item.message) for item in caught if item.category is RuntimeWarning]
    assert len(messages) == 1 and messages[0].startswith(f"{method}: a 'clip' species runs out in 2 node(s), but")
    for name in species:
        assert_array_equal(_end(model, name), np.maximum(expected[name], 0))
    for name in rates:
        assert_array_equal(model.estimated_rates[name][:, 0], turnover[name])


@EXPLICIT
def test_a_large_number_beside_it_hides_no_loss(method):
    for large in (0.0, 1e10):
        model = _solve(_batch(method, dict(A=0.0142, B=0.0809, Q=0.0, X=large),
                              dict(R=MONOD, W='2.17 * B / (0.0224 + B)'),
                              dict(A='0.376 - R', B='0.307 - W', Q='W', X='0')))
        assert _end(model, 'B')[0] > 1e-3
        assert_allclose(_end(model, 'B') + _end(model, 'Q'), 0.0809 + 0.0307, rtol=1e-9)


@EXPLICIT
def test_a_stored_rate_can_be_infinite_without_the_species(method):
    model = _solve(_batch(method, dict(A=0.06, P=0.0), dict(R=MONOD, L='1e-3 / A'), dict(A='0.3 - R', P='R'), steps=5))
    assert_allclose(_end(model, 'P'), 0.21, rtol=1e-4)


@EXPLICIT
def test_round_off_in_a_raise_species_does_not_reject_the_new_step(method):
    initial = np.linspace(0.01, 0.09, 200)
    model = _batch(method, dict(A=initial, E=0.0, P=0.0), dict(R=MONOD),
                   dict(A='-R', E='0.3 * R - 0.1 * R - 0.2 * R', P='R'), N=200)
    model.species['E']['negative_policy'] = 'raise'
    assert_allclose(_end(_solve(model), 'P'), initial, rtol=1e-9)


@EXPLICIT
def test_no_warning_if_the_node_does_not_keep_a_valid_ordinary_step(method):
    # B ends below 0 in both steps: the new one is used. The ordinary step of the other model is already NaN.
    species, rates = dict(A=0.06, B=0.01, P=0.0), dict(R=MONOD)
    lowered = _batch(method, species, rates, dict(A='-R', B='-0.5', P='R'), negative_tol=10.0)
    lowered.species['B']['negative_policy'] = 'raise'
    undefined = _batch(method, species, rates, dict(A='-R', B='log(0 * A)', P='R'))
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter('always')
        _solve(lowered)
        undefined.integrate_one_timestep(1)
    assert not [item for item in caught if 'runs out' in str(item.message)]
    assert_allclose(_end(lowered, 'P'), 0.06, rtol=1e-6)
