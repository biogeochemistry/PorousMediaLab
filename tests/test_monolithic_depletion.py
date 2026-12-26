"""Mass created when a 'clip' species runs out inside a monolithic column step."""

import warnings

import numpy as np
from numpy.testing import assert_array_equal
import pytest

from porousmedialab import (
    Column, Fixed, MonolithicSolverError, NegativeConcentrationError, NoFlux, Reservoir, _monolithic, reaction_backend,
)

TOLERANCES = {'default': (1e-3, 1e-6), 'tight': (1e-6, 1e-10)}
WORK = ('attempts', 'accepted_steps', 'rejected_steps', 'positivity_rejected')


@pytest.fixture(params=('numpy', 'compiled'))
def backend(request):
    if request.param == 'compiled' and not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    return request.param


def _column(backend, species, rates, dcdt, constants, *, top=None, solids=(), tolerance='default', nodes=5,
            D=1e-2, dt=0.1, w=0.0, **options):
    rtol, atol = TOLERANCES.get(tolerance, tolerance)
    column = Column(1.0, 1.0 / (nodes - 1), 100.0 * dt, dt, w, streaming=True, ode_method='batched_stiff',
                    coupling='monolithic', reaction_backend=backend, rtol=rtol, atol=atol, **options)
    for name, value in species.items():
        if name in solids:
            column.add_species(name, theta=1.0, init_conc=value, mobile=False)
            continue
        start = float(np.ravel(value)[0])
        bc = {None: NoFlux(), 'fixed': Fixed(start), 'reservoir': Reservoir(5.0, conc=start, source=0.0)}[top]
        column.add_species(name, theta=1.0, D=1e-9 if top is None else D, init_conc=value, top=bc, bottom=NoFlux())
    column.constants.update(constants)
    column.rates.update(rates)
    column.dcdt.update(dcdt)
    return column


def _mineral(backend, share=0.51, k=1e8, **options):
    """A mineral that buffers Ca and runs out at ``share`` of the first step."""
    return _column(backend, dict(Ca=0.5, M=0.1 * share, S=0.0),
                   dict(Rs='sink * Ca / (Ca + 1e-9)', Rd='k * M * (K - Ca)'),
                   dict(Ca='-Rs + Rd', M='-Rd', S='Rs'), dict(k=k, K=0.5, sink=1.0),
                   solids=('M', 'S'), **options)


def _created(column):
    return max(float(np.sum(np.abs(column.mass_balance()[name].clamp))) for name in column.species)


def _work(column):
    return [getattr(column.monolithic_solver_stats, name) for name in WORK]


def _no_floor(atol, rows):
    return np.full(len(atol), -np.inf)


def _without_check(monkeypatch, build, steps=1):
    """Run the same model with the clip floors switched off."""
    with monkeypatch.context() as patch:
        patch.setattr(_monolithic, 'clip_floor', _no_floor)
        return _run(build(), steps)


def _run(column, steps=1):
    for _ in range(steps):
        column.step(column.dt)
    return column


def _assert_same(new, old):
    assert _work(new) == _work(old)
    for name in new.species:
        assert_array_equal(new.profiles[name], old.profiles[name])


@pytest.mark.parametrize('top', (None, 'fixed', 'reservoir'))
@pytest.mark.parametrize('share', (0.2, 0.51, 0.9))
def test_a_mineral_that_runs_out_creates_no_mass(backend, top, share):
    column = _run(_mineral(backend, share, top=top))
    assert _created(column) <= 1.1e-6
    assert column.monolithic_solver_stats.attempts <= 80


@pytest.mark.parametrize('k', (1e8, 1e9))
def test_a_fast_mineral_at_tight_tolerances(backend, k):
    """M runs out within a few steps, and many steps are left after that."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        column = _run(_mineral(backend, k=k, tolerance='tight'))
    assert _created(column) <= 1e-8


def _constant_sink(backend):
    return _column(backend, dict(A=0.25, P=0.0), dict(R='k'), dict(A='-R', P='R'), dict(k=1.0), solids=('P',))


def _undershoot(backend):
    x = np.linspace(0.0, 1.0, 21)
    return _column(backend, dict(A=np.where(x < 0.3, 0.0, 1.0), P=0.0), dict(R='k * A / (Km + A)'),
                   dict(A='-R', P='R'), dict(k=1e-3, Km=1e-2), top='fixed', solids=('P',), nodes=21,
                   D=5e-3, w=1.0, dt=0.05)


@pytest.mark.parametrize('build', (_constant_sink, _undershoot))
def test_a_smaller_step_is_not_tried_where_it_cannot_help(backend, build, monkeypatch):
    """The exact solution of the discrete column is negative here."""
    new = _run(build(backend), 5)
    old = _without_check(monkeypatch, lambda: build(backend), 5)
    assert _created(new) > 1e-4
    _assert_same(new, old)


def _fed(backend, src=0.01, **options):
    """The mineral has a small source, so it never runs out completely."""
    return _column(backend, dict(Ca=0.5, M=0.051, S=0.0),
                   dict(Rs='sink * Ca / (Ca + 1e-9)', Rd='k * M * (K - Ca)', Rb='src * S / (S + 1e-3)'),
                   dict(Ca='-Rs + Rd', M='-Rd + Rb', S='Rs - Rb'), dict(k=1e8, K=0.5, sink=1.0, src=src),
                   solids=('M', 'S'), **options)


def _weak(backend, OM=1.0, **options):
    """The sink of O2 ignores O2 and becomes weaker with time."""
    return _column(backend, dict(O2=0.02, OM=OM, P=0.0), dict(R='k * OM'), dict(O2='-R', OM='-R', P='R'),
                   dict(k=1.0), solids=('OM', 'P'), **options)


@pytest.mark.parametrize('src', (0.01, 0.1))
@pytest.mark.parametrize('top', (None, 'fixed', 'reservoir'))
def test_a_mineral_with_a_source_does_not_chatter(backend, top, src):
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        column = _run(_fed(backend, src, top=top))
    assert _created(column) <= 5e-6
    assert column.monolithic_solver_stats.attempts <= 120


@pytest.mark.parametrize('tolerance', TOLERANCES)
def test_a_sink_that_becomes_weaker_costs_few_steps(backend, tolerance):
    """An entry below the floor at the start is not checked. Every step would be rejected there."""
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        column = _run(_weak(backend, tolerance=tolerance), 2)
    assert column.monolithic_solver_stats.attempts <= 80


def test_a_sink_that_keeps_its_rate_is_not_rejected(backend, monkeypatch):
    """The nodes run out one after the other. A smaller step would not reduce the clip."""
    def build():
        return _weak(backend, OM=np.linspace(0.3, 1.5, 41), nodes=41, tolerance='tight')
    _assert_same(_run(build(), 2), _without_check(monkeypatch, build, 2))


@pytest.mark.parametrize('rate, steps', (('0.01 * TIME', 1), ('TIME', 1), ('1 - TIME', 1), ('0.1 * sin(3.141592653589793 * TIME)**2', 3)))
def test_a_sink_that_ignores_the_species_is_not_rejected(backend, monkeypatch, rate, steps):
    """The reactions take as much without the species at one end of the step. Below the floor a smaller step cannot help."""
    def build():
        return _column(backend, dict(A=1e-5 if '0.01' in rate else 1e-3, P=0.0), dict(R=rate), dict(A='-R', P='R'), {},
                       solids=('A', 'P'), nodes=3, dt=1.0, non_negative_rates=False)
    _assert_same(_run(build(), steps), _without_check(monkeypatch, build, steps))


def test_growth_from_below_atol_is_not_suppressed(backend, monkeypatch):
    """A decays until X = 0.25 and then grows. The changed tangent would hold A slightly below zero."""
    def build():
        return _column(backend, dict(A=1e-7, X=0.0), dict(R='k * A * (X - 0.25 - A)'), dict(A='s + R', X='1.0'),
                       dict(k=3e3, s=1e-7), solids=('A', 'X'), nodes=3, dt=1.0, non_negative_rates=False)
    new = _run(build())
    _assert_same(new, _without_check(monkeypatch, build))
    np.testing.assert_allclose(new.profiles['A'], 0.74956, rtol=1e-3)


@pytest.mark.parametrize('extra', (False, True))
@pytest.mark.parametrize('first, start, s, k', ((1e-5, 1e-5, 3e-6, 1e4), (2e-3, 1e-6, 1e-6, 1e4), (1e-5, 3e-7, 2e-6, 1e4)))
def test_growth_beside_a_node_that_runs_out(backend, first, start, s, k, extra):
    """A runs out at node 0 only (H = 1). At the other nodes it decays until X = 0.25 and then grows."""
    H, opening = np.array([1.0, 0.0, 0.0]), np.array([first, start, start])
    column = _column(backend, dict(A=opening, X=0.0), dict(R='(1 - H) * k * A * (X - 0.25 - A) - H * A / (1e-8 + A)'),
                     dict(A='s * (1 - H) + R', X='1.0'), dict(H=H, k=k, s=s), solids=('A', 'X'), nodes=3, dt=1.0,
                     non_negative_rates=False, negative_tol=0.0)
    if extra:
        # Q is A without its source, so it stays positive. A lost growth of A takes it below zero.
        column.add_species('Q', theta=1.0, init_conc=opening + 1.01 * s, mobile=False, negative_policy='raise')
        column.dcdt['Q'] = 'R'
    _run(column)
    assert column.monolithic_solver_stats.positivity_rejected > 0
    np.testing.assert_allclose(column.profiles['A'][1:], 0.75, rtol=5e-3)


@pytest.mark.parametrize('extra', (False, True))
def test_a_species_that_ran_out_can_grow_again(backend, extra):
    """The rate changes its sign at X = 0.25. Its slope just above zero would hold A slightly below zero."""
    start, s = 1e-4, 1e-5
    column = _column(backend, dict(A=start, X=0.0), dict(R='k * A * (X - 0.25 - A) / (d + A)'), dict(A='s + R', X='1.0'),
                     dict(k=3.0, d=1e-9, s=s), solids=('A', 'X'), nodes=3, dt=1.0, non_negative_rates=False, negative_tol=0.0)
    if extra:
        # Q is A without the rest of its source, so it stays positive.
        column.add_species('Q', theta=1.0, init_conc=start + s, mobile=False, negative_policy='raise')
        column.dcdt['Q'] = 'R'
    _run(column)
    assert column.monolithic_solver_stats.positivity_rejected > 0
    # The default tolerance does not resolve the start of the growth, so the limit is wide. A lost growth gives 0.
    np.testing.assert_allclose(column.profiles['A'], 0.4518, rtol=5e-2)


def _growing(backend, start, k, d, s, tolerance='default'):
    """A solid that stays near zero until t = 0.25 and grows to about TIME - 0.25 after it."""
    return _column(backend, dict(A=start), dict(R='k * A * (TIME - 0.25 - A) / (d + A)'), dict(A='s + R'),
                   dict(k=k, d=d, s=s), solids=('A',), nodes=3, dt=1.0, tolerance=tolerance, non_negative_rates=False)


@pytest.mark.parametrize('model, exact', (
    ((1e-5, 1.0, 1e-7, 1e-5), 0.222371), ((1e-3, 3.0, 1e-7, 1e-5), 0.451802),
    ((1e-5, 3.0, 1e-9, 1e-6, (1e-4, 1e-7)), 0.451800)))
def test_a_held_species_is_released_when_it_starts_to_grow(backend, model, exact):
    """The solver without the check is within 0.1 % here. A species that is held through one long step stays at zero."""
    column = _run(_growing(backend, *model))
    assert column.monolithic_solver_stats.positivity_rejected > 0
    np.testing.assert_allclose(column.profiles['A'], exact, rtol=1e-2)


def _refilled(backend, sink, constants, start, *, supply='s', dt=1.0, decay='', nodes=3, **options):
    """A solid with a supply and a sink that ends inside the step."""
    return _column(backend, dict(A=start), dict(R=f'V * A / (K + A) * {sink}'), dict(A=f'{supply} - R{decay}'), constants,
                   solids=('A',), nodes=nodes, dt=dt, non_negative_rates=False, **options)


@pytest.mark.parametrize('sink, constants, start, decay, dt, steps, exact', (
    ('where(TIME < t0, 1, 0)', dict(V=1.0, K=1e-8, s=1e-3, t0=0.113), 1e-4, '', 0.1, 3, 1.87e-4),
    ('where(TIME < t0, 1 - TIME / t0, 0)', dict(V=0.1, K=1e-9, s=1e-4, t0=0.38), 3e-4, '', 1.0, 1, 6.20252741e-5),
    ('where(TIME < t0, (1 - TIME / t0)**2, 0)', dict(V=1.0, K=1e-8, s=5e-5, t0=0.08, b=0.1), 1e-5, ' - b * A', 1.0, 1,
     4.39774534e-5),
    ('exp(-(TIME / t0)**4)', dict(V=0.3, K=1e-8, s=2e-4, t0=0.08), 3e-5, '', 1.0, 1, 1.72962264e-4)),
    ids=('jump', 'ramp', 'smooth', 'slow'))
def test_a_held_species_is_refilled_when_its_sink_ends(backend, sink, constants, start, decay, dt, steps, exact):
    """The slope of the rate is zero or negative at the end of the step, so only the total rate shows the refill."""
    column = _run(_refilled(backend, sink, constants, start, dt=dt, decay=decay), steps)
    np.testing.assert_allclose(column.profiles['A'], exact, rtol=5e-2)


@pytest.mark.parametrize('supply, sink, constants, start, exact', (
    ('4 * s * TIME * (1 - TIME)', '(1 - TIME / t0)**2', dict(V=0.1, K=5e-10, s=2e-4, t0=0.25), 1e-5, 1.134633e-4),
    ('4 * s * TIME * (1 - TIME)', '1', dict(V=0.1, K=5e-10, s=4e-4, t0=0.32), 1e-5, 2.022229e-4),
    ('s * where(sin(w * (TIME - 0.4)) > 0, sin(w * (TIME - 0.4)), 0)', '(1 - TIME / t0)',
     dict(V=3.0, K=5e-10, s=2e-4, t0=0.15, w=2.0 * np.pi), 3e-4, 6.366198e-5),
    ('4 * s * TIME * (1 - TIME)', '(1 - TIME / t0)', dict(V=1.0, K=1e-9, s=1e-4, t0=0.15), 3e-5, 6.262e-5)),
    ids=('smooth', 'jump', 'window', 'below zero'))
def test_a_supply_that_is_zero_at_the_end_of_the_step_refills(backend, supply, sink, constants, start, exact):
    """In the third case the supply is zero at the start of the step as well, so the held entry has no rate there.

    In the fourth case the species starts just below zero, where a long step does not see its sink.
    """
    column = _run(_refilled(backend, f'where(TIME < t0, {sink}, 0)', constants, start, supply=supply))
    assert column.monolithic_solver_stats.positivity_rejected > 0
    np.testing.assert_allclose(column.profiles['A'], exact, rtol=2e-2)


@pytest.mark.parametrize('sink, constants, start, exact', (
    ('(1 - TIME / t0)', dict(V=1.0, K=5e-10, s=4e-4, t0=0.08, t1=0.7, w=0.03), 1e-5, 2.12694e-5),
    ('1', dict(V=1.0, K=5e-10, s=1e-3, t0=0.08, t1=0.55, w=0.03), 3e-5, 5.31736e-5)), ids=('ramp', 'jump'))
def test_a_pulse_of_supply_is_not_stepped_over(backend, sink, constants, start, exact):
    """Between the end of the sink and the pulse the species has no slope, so its test must go on."""
    column = _run(_refilled(backend, f'where(TIME < t0, {sink}, 0)', constants, start, supply='s * exp(-((TIME - t1) / w)**2)'))
    np.testing.assert_allclose(column.profiles['A'], exact, rtol=5e-2)


def _partners(backend, start, rates, dcdt, constants, **options):
    return _column(backend, start, rates, dcdt, constants, solids=tuple(start), nodes=3, non_negative_rates=False, **options)


def test_a_refill_is_found_beside_a_partner_that_ran_out(backend):
    """X runs out and stops the sink of A. At one atol it would keep the sink running."""
    column = _run(_partners(backend, dict(A=1e-5, X=1e-5), dict(R='V * A / (K + A) * where(TIME < 0.15, 1, X / (1e-6 + X))',
                                                                D='3 * X / (1e-9 + X)'),
                            dict(A='s - R', X='1e-5 - D'), dict(V=0.3, K=1e-8, s=2e-4), dt=1.0))
    assert column.monolithic_solver_stats.positivity_rejected > 0
    np.testing.assert_allclose(column.profiles['A'], 1.699992e-4, rtol=1e-2)


def test_a_partner_that_ran_out_does_not_feign_a_refill(backend):
    """X inhibits the sink of A above 1.22e-7. At one atol it would switch the sink off, and the step count explodes."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        column = _run(_partners(backend, dict(A=1.66e-3, X=0.0409, B=0.0),
                                dict(R='0.0572 * A / (6.38e-7 + A) * where(X < 1.22e-7, 1, 0)', D='2.47 * X / (1.63e-8 + X)'),
                                dict(A='s - R', X='2.34e-4 - D', B='R'), dict(s=1.6e-3), dt=0.5))
    np.testing.assert_allclose(column.profiles['B'], 2.46e-3, rtol=1e-3)
    assert column.monolithic_solver_stats.attempts <= 600


def test_a_species_beside_one_that_ran_out_is_tested(backend):
    """X runs out and is held. A stays at 7e-10 until its sink ends at 0.55, so the check never rejects a step because of A."""
    column = _run(_partners(backend, dict(A=3e-4, X=3e-4), dict(R='0.3 * A / (1e-6 + A) * where(TIME < 0.55, 1, X / (1e-6 + X))',
                                                                D='0.1 * X / (1e-8 + X)'),
                            dict(A='s - R', X='1e-7 - D'), dict(s=2e-4), dt=1.0))
    assert column.monolithic_solver_stats.positivity_rejected > 0
    np.testing.assert_allclose(column.profiles['A'], 9.0e-5, rtol=1e-2)


@pytest.mark.parametrize('start, constants, exact', (
    (dict(A=1e-5, X=5e-5), dict(s=2e-4, u=1e-7, W=0.1, L=1e-7), 1.998823e-4),
    (dict(A=3e-4, X=7e-4), dict(s=1e-3, u=1e-5, W=3.0, L=1e-9), 9.998573e-4)))
def test_a_held_species_takes_nothing_from_its_partner(backend, start, constants, exact):
    """X is held near zero and has two sinks. A tangent at 1e-3 atol takes 8 to 11 % of A."""
    column = _run(_partners(backend, start, dict(R='1e10 * A * X', D='W * X / (L + X)'), dict(A='s - R', X='u - R - D'),
                            constants, dt=1.0))
    assert column.monolithic_solver_stats.positivity_rejected > 0
    np.testing.assert_allclose(column.profiles['A'], exact, rtol=2e-3)


def test_a_held_species_with_two_sinks_changes_its_direction(backend):
    """B is held. Its own sink ends at 0.55, then the reaction with C takes the supply of B, so B never refills."""
    column = _run(_partners(backend, dict(B=1e-5, C=3e-5), dict(R='10 * B / (1e-9 + B) * where(TIME < 0.55, 1, 0)', Q='1e6 * C * B'),
                            dict(B='1e-4 - R - Q', C='3e-4 - Q'), {}, dt=1.0))
    assert column.monolithic_solver_stats.positivity_rejected > 0
    np.testing.assert_allclose(column.profiles['C'], 2.853e-4, rtol=5e-3)


@pytest.mark.parametrize('start, end', ((0.3, 0.7), (0.4, 0.8)))
def test_a_second_sink_that_works_only_inside_the_step(backend, start, end):
    """Both ends of a long step see the same sinks, only its middle shows the second one."""
    column = _run(_partners(backend, dict(A=1e-5, P=0.0, Q=0.0),
                            dict(R='A / (1e-8 + A)', Z=f'where(TIME < {start}, 0, where(TIME < {end}, 10, 0)) * A / (1e-8 + A)'),
                            dict(A='1e-4 - R - Z', P='R', Q='Z'), {}, dt=1.0))
    np.testing.assert_allclose(column.profiles['Q'], 3.636364e-5, rtol=1e-2)


@pytest.mark.parametrize('switch, exact', (('where(TIME < 0.25, 0, 1)', 1.13051e-4), ('1', 1.13083e-4)), ids=('switch', 'always'))
def test_a_held_species_feeds_a_second_order_sink(backend, switch, exact):
    """X runs out until 0.25. Then its supply keeps it near 0.12 atol, and most of it goes into the second-order sink."""
    column = _run(_partners(backend, dict(X=1e-5 if '0.25' in switch else 1e-6, P=0.0),
                            dict(R='where(TIME < 0.25, 0.1, 0) * X / (5e-10 + X)', Q=f'1e10 * X * X * {switch}'),
                            dict(X='2e-4 - R - 400 * X - Q', P='Q'), {}, dt=1.0))
    np.testing.assert_allclose(column.profiles['P'], exact, rtol=2e-2)


@pytest.mark.parametrize('K, exact', ((1e-9, 3.724538e-5), (1e-8, 3.909469e-5)))
def test_a_held_species_feeds_two_weak_sinks(backend, K, exact):
    """After 0.25 the first sink is saturated far below the supply. The supply lifts X to 0.5 atol, where the second sink takes a quarter."""
    column = _run(_partners(backend, dict(X=1e-5, P=0.0),
                            dict(R='where(TIME < 0.25, 0.1, 0) * X / (5e-10 + X)', Q='1.5e-4 * X / (1e-6 + X)'),
                            dict(X=f'2e-4 - R - 1.5e-4 * X / ({K} + X) - Q', P='Q'), {}, dt=1.0))
    np.testing.assert_allclose(column.profiles['P'], exact, rtol=6e-2)


@pytest.mark.parametrize('top', (Fixed(1e-3), Reservoir(5.0, conc=1e-3, source=0.0)), ids=('fixed', 'reservoir'))
def test_solutes_that_arrive_beside_a_used_up_species_cost_few_steps(backend, top):
    """The solutes cross the range below one atol in one node after the other. The model without the check needs 30 attempts."""
    column = Column(1.0, 0.02, 100.0, 1.0, 0.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend)
    column.add_species('A', theta=1.0, init_conc=1e-3, mobile=False)
    column.rates['R'], column.dcdt['A'] = '0.02 * A / (1e-6 + A)', '-R'
    for i, name in enumerate(('O2', 'NO3', 'SO4')):
        column.add_species(name, theta=1.0, D=1e-2 * (1.0 + 0.3 * i), init_conc=0.0, top=top, bottom=NoFlux())
        column.dcdt[name] = f'-0.01 * {name}'
    _run(column)
    assert column.monolithic_solver_stats.positivity_rejected > 0
    assert column.monolithic_solver_stats.attempts <= 40


def test_a_stationary_profile_below_atol_is_not_a_refill(backend):
    """Diffusion carries the supply of the middle node to the sinks at the ends."""
    column = Column(1.0, 0.5, 100.0, 1.0, 0.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend)
    column.add_species('X', theta=1.0, init_conc=1e-4, mobile=False)
    column.add_species('Y', theta=1.0, D=1e3, init_conc=np.array([2.5e-7, 5e-7, 2.5e-7]), top=NoFlux(), bottom=NoFlux())
    column.constants.update(feed=np.array([0.0, 2e-3, 0.0]), loss=np.array([8e3, 0.0, 8e3]))
    column.rates['R'] = '0.1 * X / (1e-9 + X)'
    column.dcdt.update(X='-R', Y='feed - loss * Y')
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        _run(column)
    np.testing.assert_allclose(column.profiles['Y'], (2.5e-7, 5e-7, 2.5e-7), rtol=0.0, atol=1e-8)
    assert column.monolithic_solver_stats.attempts <= 35


@pytest.mark.parametrize('sink, constants, start, exact', (
    ('1', dict(V=0.1, K=1e-9, s=4e-4, t0=0.45, t1=0.7), 1e-4, 1.785714e-5),
    ('(1 - TIME / t0)', dict(V=1.0, K=1e-9, s=1e-3, t0=0.25, t1=0.4), 3e-4, 2.8149e-5)), ids=('jump', 'ramp'))
def test_a_supply_that_ends_soon_after_the_sink_refills(backend, sink, constants, start, exact):
    """One long step contains the end of the sink and the end of the supply, both in its first half."""
    column = _run(_refilled(backend, f'where(TIME < t0, {sink}, 0)', constants, start, supply='s * where(TIME < t1, 1 - TIME / t1, 0)'))
    np.testing.assert_allclose(column.profiles['A'], exact, rtol=5e-2)


def test_a_steady_reservoir_profile_is_no_refill(backend):
    """Y stays below one atol and only passes from the reservoir to a sink in the last node. X runs out there and is refilled."""
    start, last = np.array([7.5e-8, 5e-8, 2.5e-8]), np.array([0.0, 0.0, 1.0])
    column = Column(1.0, 0.5, 100.0, 1.0, 0.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                    rtol=1e-3, atol=1e-6, non_negative_rates=False)
    column.add_species('X', theta=1.0, init_conc=0.01 - 0.0099 * last, mobile=False)
    column.add_species('Y', theta=1.0, D=1000.0, init_conc=start, top=Reservoir(0.25, conc=start[0], source=5e-5), bottom=NoFlux())
    column.constants.update(last=last, loss=8000.0 * last)
    column.rates['R'] = 'last * where(TIME < 0.05, 0.1 * X / (1e-9 + X), -0.01)'
    column.dcdt.update(X='-R', Y='-loss * Y')
    np.testing.assert_allclose(_run(column).profiles['Y'], start, rtol=1e-9)
    assert 0 < column.monolithic_solver_stats.positivity_rejected
    assert column.monolithic_solver_stats.attempts <= 80


@pytest.mark.parametrize('end, exact', ((2.0, 0.0), (0.5, 1.071429e-4)), ids=('in balance', 'refill'))
def test_a_reservoir_below_one_atol(backend, end, exact):
    """The sinks of the sediment keep the reservoir at 0.24 atol. That is no refill, and the end of all sinks is one."""
    column = Column(0.4, 0.1, 100.0, 1.0, 0.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                    rtol=1e-3, atol=1e-6, non_negative_rates=False)
    column.add_species('X', theta=1.0, D=300.0, init_conc=1e-3, top=Reservoir(1.0, conc=1e-3, source=3e-4), bottom=NoFlux())
    column.add_species('P', theta=1.0, init_conc=0.0, mobile=False)
    column.constants['sediment'] = np.array([0.0, 1.0, 1.0, 1.0, 1.0])
    column.rates['R'] = f'sediment * where(TIME < {end}, 1e4 * X + where(TIME < 0.003, 10, 0) * X / (1e-7 + X), 0)'
    column.dcdt.update(X='-R', P='R')
    np.testing.assert_allclose(_run(column).profiles['X'][0], exact, rtol=2e-2, atol=1e-6)
    assert 0 < column.monolithic_solver_stats.positivity_rejected
    assert column.monolithic_solver_stats.attempts <= 250


@pytest.mark.parametrize('r, end, init_conc, tolerance, exact', (
    (1e3, 0.3, (5e-5, 5e-5, 1e-5), 'default', 1.751875e-5),
    (250.0, 0.5, (1e-4, 1e-4, 1e-5), (1e-4, 1e-7), 1.2575e-5),
), ids=('beside small nodes', 'in a small node'))
def test_a_refill_starts_in_one_node(backend, r, end, init_conc, tolerance, exact):
    """X ran out below the floor in one node only. The supply is in the last node, and diffusion shares it with the others."""
    rtol, atol = TOLERANCES.get(tolerance, tolerance)
    column = Column(1.0, 0.5, 100.0, 1.0, 0.0, streaming=True, ode_method='batched_stiff', coupling='monolithic', reaction_backend=backend,
                    rtol=rtol, atol=atol, non_negative_rates=False)
    column.add_species('X', theta=1.0, D=0.25 * r, init_conc=np.array(init_conc), top=NoFlux(), bottom=NoFlux())
    column.constants['feed'] = np.array([0.0, 0.0, 1e-4])
    column.rates['R'] = f'where(TIME < {end}, 0.05, 0) * X / (1e-8 + X)'
    column.dcdt['X'] = 'feed - R'
    _run(column)
    assert column.monolithic_solver_stats.positivity_rejected > 0
    np.testing.assert_allclose(column.profiles['X'][2], exact, rtol=2e-2)


def test_the_order_of_the_species_does_not_matter(backend):
    """A species is released only in a step that is accepted for all species."""
    ends = []
    for names in (('A', 'B'), ('B', 'A')):
        start = dict(A=1e-5, B=1e-7)
        column = _partners(backend, {name: start[name] for name in names},
                           dict(R='where(TIME < 0.45, 0.1, 0) * A / (5e-10 + A)', G='where(TIME < 0.45, 0, 0.1) * A'),
                           dict(A='2e-6 - R + G', B='where(TIME < 0.45, 0, 1e-5)'), {}, dt=0.5)
        ends.append(_run(column, 2).profiles['A'])
    np.testing.assert_allclose(ends[0], ends[1], rtol=1e-9)


def test_a_sink_that_fades_while_the_species_runs_out(backend):
    """At the end of the first step the rate is zero for two reasons. Time explains the loss, but A ran out before."""
    column = _run(_partners(backend, dict(A=1e-4, P=0.0), dict(R='2e5 * exp(-1e8 * TIME) * A / (1e-11 + A)'),
                            dict(A='-R', P='R'), {}, dt=1.0))
    assert column.clamp_count.max_correction <= 1.01e-6
    np.testing.assert_allclose(column.profiles['P'], 1e-4, rtol=2e-2)


@pytest.mark.parametrize('t0, mu, exact', ((0.21, 15.0, 1.392948e-3), (0.333, 8.0, 9.883588e-5)))
def test_a_growth_begins_when_the_sink_of_a_held_species_ends(backend, t0, mu, exact):
    """The solver without the check is within 1 % here. The start of the growth has to be found within a small part of `atol`."""
    column = _run(_column(backend, dict(A=1e-5), dict(R='V * A / (K + A) * where(TIME < t0, 1, 0)',
                                                      G='mu * where(TIME > t0, TIME - t0, 0) * A'),
                          dict(A='s + G - R'), dict(s=4e-5, V=2.0, K=1e-8, mu=mu, t0=t0), solids=('A',), nodes=3, dt=1.0,
                          tolerance=(1e-4, 1e-7), non_negative_rates=False))
    assert column.monolithic_solver_stats.positivity_rejected > 0
    np.testing.assert_allclose(column.profiles['A'], exact, rtol=1e-2)


def test_a_growth_below_atol_is_not_stepped_over(backend):
    """The growth rate reaches 850 per time unit. A step that is long against it damps the growth, and the error test sees nothing."""
    column = _run(_column(backend, dict(A=1.5e-6), dict(R='V * A / (K + A) * where(TIME < t0, 1, 0)',
                                                        G='mu * where(TIME > t0, TIME - t0, 0) * A * where(A < 1, 1 - A, 0)'),
                          dict(A='s + G - R'), dict(s=7e-7, V=0.46, K=3e-9, mu=1505.0, t0=0.43647), solids=('A',), nodes=3,
                          dt=1.0, tolerance=(1e-4, 1e-7), non_negative_rates=False))
    np.testing.assert_allclose(column.profiles['A'], 1.0, rtol=1e-3)


@pytest.mark.parametrize('top, D, alpha', (('fixed', 0.05, 0.0), ('fixed', 1e-9, 0.05), ('reservoir', 1e-9, 0.05)))
def test_a_held_species_is_refilled_by_transport(backend, top, D, alpha):
    """The sink ends at 0.37. After that A comes from the top water by diffusion or irrigation."""
    def profile(rate, first, dt, **options):
        column = _column(backend, dict(A=np.r_[1e-3, np.full(10, first)]), dict(R=rate), dict(A='-R'),
                         dict(t0=0.37, below=np.r_[0.0, np.ones(10)]), nodes=11, D=D, dt=dt, top=top, **options)
        if alpha:
            column.add_nonlocal_exchange('A', alpha, c0='top')
        return _run(column)
    empty = profile('0 * A * t0 * below', 0.0, 0.63, tolerance='tight')
    new = profile('30 * below * A / (1e-8 + A) * where(TIME < t0, 1, 0)', 1e-4, 1.0)
    assert new.monolithic_solver_stats.positivity_rejected > 0
    np.testing.assert_allclose(new.profiles['A'][1:], empty.profiles['A'][1:], rtol=5e-2, atol=2e-6)


@pytest.mark.parametrize('dt, max_step', ((1.0, 0.01), (2.0**21, 1.0)))
def test_steps_that_do_not_advance_the_model_time_are_refused(backend, dt, max_step):
    """One unit in the last place of TIME is 0.25 here."""
    start = 2.0**50
    column = Column(1.0, 0.5, start + 10.0 * dt, dt, 0.0, tstart=start, streaming=True, ode_method='batched_stiff',
                    coupling='monolithic', reaction_backend=backend, non_negative_rates=False, max_step=max_step)
    column.add_species('A', theta=1.0, init_conc=0.0, mobile=False)
    column.constants['start'] = start
    column.rates['R'] = 'TIME - start'
    column.dcdt['A'] = 'R'
    with pytest.raises(MonolithicSolverError, match='underflow'):
        column.step(dt)


@pytest.mark.parametrize('supply', (1e-5, 1e-4, 1e-3))
def test_a_species_with_a_supply_is_held_near_zero(backend, supply):
    """A species that is held at -atol creates more mass, and a later growth starts from there."""
    column = _run(_column(backend, dict(A=0.1, P=0.0), dict(R='A / (1e-9 + A)'), dict(A='s - R', P='R'), dict(s=supply),
                          solids=('A', 'P'), nodes=3, dt=1.0))
    assert column.monolithic_solver_stats.positivity_rejected > 0
    assert column.clamp_count.max_correction <= 3.01e-7


def test_a_species_that_starts_below_zero_is_checked(backend):
    """Its sink reads 0 at the start and at the end of a step, but takes its full rate in a stage just above zero."""
    column = _run(_column(backend, dict(A=1e-4, P=0.0), dict(R='A / (1e-13 + A)'), dict(A='s - R', P='R'), dict(s=1e-4),
                          solids=('P',), nodes=3))
    assert column.clamp_count.max_correction <= 1.01e-6


def test_a_source_that_feeds_itself_only_near_zero_does_not_end_the_hold(backend):
    """The slope is positive just above zero, but at one atol the species still shrinks. Without the hold the step count explodes."""
    column = _run(_column(backend, dict(A=1e-4), dict(R='V * A / (1e-11 + A)', G='0.1 * V * A / (1e-9 + A)'), dict(A='s - R + G'),
                          dict(V=0.1, s=1e-3), solids=('A',), nodes=3, dt=1.0, non_negative_rates=False))
    assert column.monolithic_solver_stats.attempts <= 60


def _metal(backend, ksp, k, **options):
    """Metal in excess sulfide. Nearly all of it is mineral at the end, and the metal left is far below atol."""
    return _column(backend, dict(Me=0.1, S=1.0, MeS=0.0), dict(R='k * (Me * S / Ksp - 1)'),
                   dict(Me='-R', S='-R', MeS='R'), dict(k=k, Ksp=ksp), nodes=3, **options)


@pytest.mark.parametrize('ksp, k', ((1e-16, 0.01), (1e-18, 0.1), (1e-20, 0.1)))
def test_a_fast_precipitation_forms_the_right_amount_of_mineral(backend, ksp, k):
    """The first steps are shorter than 16 eps times the column step."""
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        column = _run(_metal(backend, ksp, k), 5)
    np.testing.assert_allclose(column.profiles['MeS'], 0.1, rtol=1e-4)


def test_a_raise_model_keeps_its_smallest_step(backend):
    """Its driver is unchanged, so the same metal still ends with an error there."""
    with pytest.raises(MonolithicSolverError, match='underflow'):
        _run(_metal(backend, 1e-18, 0.1, negative_policy='raise'))


@pytest.mark.parametrize('node', (0, 4))
def test_every_node_is_checked(backend, node):
    column = _mineral(backend)
    mineral = np.full(5, 0.2)
    mineral[node] = 0.051
    column.set_state(dict(Ca=column.profiles['Ca'], M=mineral, S=column.profiles['S']))
    assert _created(_run(column)) <= 1.1e-6


def test_a_deficit_at_one_node_leaves_the_others_checked(backend):
    mineral = np.array([0.051, 0.051, 0.051, 0.051, -0.1])
    column = _mineral(backend)
    column.set_state(dict(Ca=column.profiles['Ca'], M=mineral, S=column.profiles['S']))
    _run(column)
    total = sum(column.profiles[name][:4] for name in ('Ca', 'M', 'S'))
    np.testing.assert_allclose(total, 0.551, rtol=0.0, atol=1.1e-6)


def _two_sinks(backend, constant, Km=1e-5, **options):
    """Z ignores A and becomes weaker, R vanishes with A."""
    return _column(backend, dict(A=0.05, B=1.0, P=0.0, Q=0.0), dict(R='A / (Km + A)', Z='z * B'),
                   dict(A='-R - Z', B='-0.5 * B', P='R', Q='Z'), dict(z=constant, Km=Km),
                   solids=('B', 'P', 'Q'), **options)


@pytest.mark.parametrize('constant', (0.3, 1e-4))
def test_a_second_sink_that_ignores_the_species(backend, constant):
    """Only the part that the species cannot supply may be created."""
    column = _run(_two_sinks(backend, constant))
    assert _created(column) <= _created(_run(_two_sinks(backend, constant, max_step=1e-4))) + 5e-6
    assert column.monolithic_solver_stats.attempts <= 85


@pytest.mark.parametrize('constant', (9.5, 100.0))
def test_a_small_sink_beside_a_large_constant_one(backend, constant):
    """The mineral loses most of its mass to a sink that ignores it. The small part feeds Ca and has to stop."""
    column = _column(backend, dict(Ca=0.5, M=0.051 * (1.0 + constant), S=0.0, Q=0.0),
                     dict(Rs='Ca / (Ca + 1e-9)', Rd='k * M * (K - Ca)', Z='z'),
                     dict(Ca='-Rs + Rd', M='-Rd - Z', S='Rs', Q='Z'), dict(k=1e8, K=0.5, z=constant),
                     solids=('M', 'S', 'Q'))
    _run(column)
    np.testing.assert_allclose(column.profiles['Ca'], 0.451, rtol=0.0, atol=1e-4)
    assert column.monolithic_solver_stats.attempts <= 80


def test_a_sink_that_grows_until_the_species_runs_out(backend):
    """The step ends below zero although the stage at its end is still above zero."""
    turnover = (np.exp(0.03) - 1.0) / 0.3
    column = _column(backend, dict(A=1.0, B=1.0, P=0.0), dict(R='k * B * A / (1e-7 + A)'), dict(A='-R', B='0.3 * B', P='R'),
                     dict(k=0.9999 / turnover), solids=('B', 'P'), nodes=3)
    assert _created(_run(column)) <= 3.3e-6


def test_a_model_without_depletion_is_bitwise_unchanged(backend, monkeypatch):
    def build():
        return _mineral(backend, share=5.0, k=1e4, top='fixed')
    _assert_same(_run(build(), 3), _without_check(monkeypatch, build, 3))


@pytest.mark.parametrize('policy', ('raise', 'allow'))
def test_other_policies_are_not_checked(policy):
    column = _mineral('numpy', negative_policy=policy)
    program = column._compile_reaction_program(column._reaction_dcdt())
    assert _monolithic.clip_rows(column, program) == ()


def test_only_reacting_clip_species_are_checked():
    column = _column('numpy', dict(A=1.0, B=1.0, C=1.0), dict(R='k * A'), dict(A='-R', B='-R'), dict(k=1.0))
    column.species['B']['negative_policy'] = 'raise'
    program = column._compile_reaction_program(column._reaction_dcdt())
    assert _monolithic.clip_rows(column, program) == (0,)


def test_a_failed_step_is_repeated_without_the_check(backend, monkeypatch):
    def build():
        return _mineral(backend, ode_max_substeps=20)
    with monkeypatch.context() as patch:
        patch.setattr(_monolithic, 'clip_floor', _no_floor)
        old = build()
        before = old.step(0.1)
    new = build()
    with pytest.warns(RuntimeWarning, match='solved again') as caught:
        after = new.step(0.1)
    assert sum('solved again' in str(w.message) for w in caught) == 1
    for name in ('Ca', 'M', 'S'):
        assert_array_equal(new.profiles[name], old.profiles[name])
        assert new.mass_balance()[name].reaction == old.mass_balance()[name].reaction
        assert new.mass_balance()[name].clamp == old.mass_balance()[name].clamp
    assert after.rate_amounts == before.rate_amounts
    assert _work(new) == _work(old)
    assert float(new.time[-1]) == float(old.time[-1])


def test_the_repeat_starts_from_the_opening_state(backend, monkeypatch):
    """With one species the transposed state shares its memory with the opening state."""
    def build(limit=4096):
        return _column(backend, dict(A=0.06), dict(R='k * A / (Km + A)'), dict(A='-R'), dict(k=1.0, Km=1e-7),
                       ode_max_substeps=limit)
    old = _without_check(monkeypatch, build)
    limit = _work(old)[0] + 1
    assert _work(_run(build()))[0] > limit
    with pytest.warns(RuntimeWarning, match='solved again'):
        new = _run(build(limit))
    _assert_same(new, old)


def test_a_raise_species_keeps_its_promise(backend, monkeypatch):
    """Q ends at 0.02 + 0.051 - 0.09 = -0.019. The mass created without the check hides that."""
    def build():
        column = _mineral(backend, negative_tol=0.0)
        column.add_species('Q', theta=1.0, init_conc=0.02, mobile=False, negative_policy='raise')
        column.dcdt['Q'] = 'Rd - 0.9 * Rs'
        return column
    assert _without_check(monkeypatch, build).profiles['Q'].min() > 0.0
    column = build()
    with warnings.catch_warnings():
        warnings.simplefilter('error')
        with pytest.raises(NegativeConcentrationError, match='Q'):
            column.step(0.1)
    np.testing.assert_allclose(column.profiles['Q'], 0.02)


def test_a_negative_result_of_the_repeat_gives_the_error_and_no_warning(backend):
    column = _mineral(backend, ode_max_substeps=20, negative_tol=0.0)
    column.add_species('Q', theta=1.0, init_conc=0.02, mobile=False, negative_policy='raise')
    column.dcdt['Q'] = '-0.9'
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        with pytest.raises(NegativeConcentrationError, match='Q'):
            column.step(0.1)
    np.testing.assert_allclose(column.profiles['Q'], 0.02)


def test_the_repeat_is_reported_once_even_as_an_error(backend):
    column = _mineral(backend, ode_max_substeps=20)
    opening = {name: column.profiles[name].copy() for name in column.species}
    with warnings.catch_warnings():
        warnings.simplefilter('error', RuntimeWarning)
        with pytest.raises(RuntimeWarning, match='solved again'):
            column.step(0.1)
        column.set_state(opening)
        column.step(0.1)


def test_the_solver_owned_ph_is_not_checked():
    column = _column('numpy', dict(DIC=2.0, Bg=0.5), dict(R='k * H2CO3'), dict(DIC='-R'), dict(k=1.0),
                     ph_coupling='implicit')
    column.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
    column.add_background_charge('Bg')
    column.step(0.1)
    program = column._compile_reaction_program(column._reaction_dcdt())
    names = [name for name, _ in zip(column._negative_policies(), program.ir.dcdt)]
    assert [names[row] for row in _monolithic.clip_rows(column, program)] == ['DIC']


def test_a_step_that_fails_without_the_check_still_fails(backend):
    column = _mineral(backend, ode_max_substeps=3)
    with pytest.raises(MonolithicSolverError, match='attempt_limit'):
        column.step(0.1)
    np.testing.assert_allclose(column.profiles['M'], 0.051)


def test_prepare_compiles_the_same_driver():
    if not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    column = _mineral('compiled')
    reaction_backend.prepare(column)
    assert column.step(0.1).monolithic_solver_stats.recompiles == 0


@pytest.mark.parametrize('build', (
    lambda backend: _mineral(backend, top='fixed'),
    lambda backend: _two_sinks(backend, 0.4, 1e-6),
    lambda backend: _growing(backend, 1e-5, 1.0, 1e-7, 1e-5),
    lambda backend: _refilled(backend, 'where(TIME < t0, 1, 0)', dict(V=1.0, K=1e-8, s=1e-3, t0=0.013), 1e-4, dt=0.1),
    lambda backend: _metal(backend, 1e-18, 0.1)), ids=('mineral', 'two sinks', 'growth', 'refill', 'metal'))
def test_backends_take_the_same_steps(build):
    if not reaction_backend.available():
        pytest.skip('compiled backend unavailable')
    numpy, compiled = (_run(build(b)) for b in ('numpy', 'compiled'))
    assert _work(numpy) == _work(compiled)
    for name in numpy.species:
        np.testing.assert_allclose(compiled.profiles[name], numpy.profiles[name], rtol=1e-10, atol=1e-14)
