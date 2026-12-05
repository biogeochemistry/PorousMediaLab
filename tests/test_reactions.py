"""Equation declarations, numerical parity, and integration with model lifecycle APIs."""

import copy
from dataclasses import asdict
from fractions import Fraction
import pickle
import re

import numpy as np
import pytest

from porousmedialab import Batch, Calibrator, Column, ExpressionError, Fixed, ReactionTable
from porousmedialab.kinetics import monod
from porousmedialab.richardsmodel import ColumnWaterFlow
from porousmedialab.stoichiometry import EquationError


METHODS = ('scipy', 'scipy_sequential', 'rk4', 'butcher5', 'batched_stiff')
SPLITTINGS = ('lie', 'strang')
MODEL_CASES = (('batch', 1), ('batch', 3), ('column', 'lie'), ('column', 'strang'))


def _batch(*names, **options):
    model = Batch(0.1, 0.01, **options)
    for name in names:
        model.add_species(name, 1.0)
    return model


def _column(*, streaming=False, method='rk4', splitting='lie', **options):
    model = Column(1, 0.1, 0.1, 0.01, porosity=lambda x: 0.7 + 0.2 * np.exp(-x),
                   ode_method=method, splitting=splitting, streaming=streaming, **options)
    model.add_species('A', D=0.1, init_conc=1.0, top=Fixed(0.9))
    model.add_species('S', init_conc=0.5, mobile=False, phase='solid', density=2.5)
    model.add_species('L', theta=model.A.theta.copy(), D=0.2, init_conc=0.1)
    return model


def _parity_model(kind, argument, method, backend):
    if kind == 'batch':
        model = Batch(0.1, 0.01, ode_method=method, N=argument, reaction_backend=backend)
        for name, value in {'A': 1.0, 'B': 0.8, 'C': 0.1, 'D': 0.4}.items():
            model.add_species(name, value * np.linspace(1, 2, argument))
        model.constants.update(k=0.3, nu=1.25, Km=0.4)
        reactions = [
            ('R1', 'A + 2 B -> C', 'k * A * B', None),
            ('R2', 'C -> A + 1/3 D', 'k * C', None),
            ('R3', '(nu) D + C -> C + 0.5 B', 'k * C * ' + monod('D', 'Km'), None),
            ('R4', {'B': -0.25, 'A': 0.25}, 'k * B', None),
        ]
    else:
        model = _column(method=method, splitting=argument, reaction_backend=backend)
        reactions = [
            ('R1', '2 A -> S', '0.5 * A', 'aqueous'),
            ('R2', 'S -> 2 A', '0.25 * S', 'S'),
            ('R3', 'A -> L', '0.1 * A', None),
        ]
    model.dcdt['A'] = '-0.01 * A'
    return model, reactions


def _assert_same_results(first, second):
    assert first.species.keys() == second.species.keys()
    for name in first.species:
        for field in ('concentration', 'rates'):
            assert first.species[name][field].tobytes() == second.species[name][field].tobytes()
    assert first.estimated_rates.keys() == second.estimated_rates.keys()
    for name, value in first.estimated_rates.items():
        assert value.tobytes() == second.estimated_rates[name].tobytes()


def _verify_parity(kind, argument, method, backend):
    declared, reactions = _parity_model(kind, argument, method, backend)
    manual, _ = _parity_model(kind, argument, method, backend)
    for name, equation, rate, per in reactions:
        declared.add_reaction(name, equation, rate, per=per)
        manual.add_rate(name, rate, per=per)
    manual.dcdt.update(declared.reaction_table().balance)
    for model in (declared, manual):
        model.solve(verbose=False)
        model.reconstruct_rates()
    _assert_same_results(declared, manual)
    return declared, manual


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize('kind,argument', MODEL_CASES)
@pytest.mark.parametrize('method', METHODS)
def test_equation_matches_manual_derivatives(kind, argument, method):
    _verify_parity(kind, argument, method, 'numpy')


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize('kind,argument', MODEL_CASES)
def test_equation_uses_compiled_backend(kind, argument):
    pytest.importorskip('numba')
    for model in _verify_parity(kind, argument, 'batched_stiff', 'compiled'):
        stats = model.reaction_solver_stats
        assert stats.last_backend == 'compiled'
        assert stats.last_backend_fallback is None
        assert stats.backend_calls == stats.calls > 0
        assert stats.fallback_calls == 0


def _calcite_model(manual):
    column = Column(1, 0.2, 0.025, 0.0025, w=5, porosity=0.99)
    for name, initial in [('Ca', 1e-2), ('CO3', 1e-4), ('SO4', 1e-5)]:
        column.add_species(name, D=50, init_conc=initial)
    for name in ('CaCO3', 'CaSO4'):
        column.add_species(name, D=5, w=0., phase='solid', init_conc=1e-5)
    column.constants.update(Ks_CaCO3=3.3e-9, Ks_CaSO4=10**-4.58, k_pre=1e-4, k_dis=1e-3)
    for anion in ('CO3', 'SO4'):
        solid = 'Ca' + anion
        aqueous = f'Ca*{anion}/Ks_{solid}'
        rates = (
            (f'R_pre_{solid}', f'Ca + {anion} -> {solid}', f'k_pre * ({aqueous}-1)', 'aqueous'),
            (f'R_dis_{solid}', f'{solid} -> Ca + {anion}', f'k_dis * {solid} * (1 - {aqueous})', 'solid'),
        )
        for name, equation, rate, per in rates:
            if manual:
                column.add_rate(name, rate, per=per)
            else:
                column.add_reaction(name, equation, rate, per=per)
    if manual:
        column.dcdt.update(Ca='-R_pre_CaCO3 + R_dis_CaCO3 - R_pre_CaSO4 + R_dis_CaSO4',
                           CO3='-R_pre_CaCO3 + R_dis_CaCO3', SO4='-R_pre_CaSO4 + R_dis_CaSO4',
                           CaCO3='R_pre_CaCO3 - R_dis_CaCO3', CaSO4='R_pre_CaSO4 - R_dis_CaSO4')
    return column


def test_calcite_gypsum_rewrite_preserves_term_order():
    declared, manual = _calcite_model(False), _calcite_model(True)
    for model in (declared, manual):
        model.solve(verbose=False)
        model.reconstruct_rates()
    _assert_same_results(declared, manual)


def _closed_inventory_drift(method, splitting, variant):
    def phi(x):
        return 0.7 + 0.2 * np.exp(-0.5 * x)

    column = Column(1, 0.1, 0.2, 0.01, porosity=phi, ode_method=method, splitting=splitting)
    aqueous = {'theta': phi(column.x)} if variant == 'unphased' else {}
    solid = {'theta': 1 - phi(column.x)} if variant == 'unphased' else {'phase': 'solid'}
    if variant == 'mass':
        solid['density'] = 2.65
    column.add_species('A', D=0.1, init_conc=1 + 0.5 * np.sin(column.x), **aqueous)
    column.add_species('S', mobile=False, init_conc=0.5, **solid)
    per_a, per_s = ('aqueous', 'solid') if variant == 'phase' else ('A', 'S')
    weight = 2 if variant == 'weighted' else 1
    column.add_reaction('Rp', {'A': -weight, 'S': 1}, '2 * A', per=per_a)
    column.add_reaction('Rd', {'S': -1, 'A': weight}, 'S', per=per_s)
    column.solve(verbose=False)
    assert column.clamp_count.total == 0
    inventory = column.inventory('A') + weight * column.inventory('S')
    return np.max(np.abs(inventory - inventory[0])) / inventory[0]


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('splitting', SPLITTINGS)
@pytest.mark.parametrize('variant', ('phase', 'species', 'mass', 'weighted', 'unphased'))
def test_closed_column_conserves_bulk_inventory(method, splitting, variant):
    assert _closed_inventory_drift(method, splitting, variant) <= 1e-12


@pytest.mark.parametrize('equation,column,message', [
    ('A + Bx -> C', 5, "Did you mean 'B'?"),
    ('A + B', 6, "missing '->'"),
    ('A -> B -> C', 8, "more than one '->'"),
    ('A <-> B', 3, 'signed rate'),
    ('A <=> B', 3, 'signed rate'),
    ('A => B', 3, 'signed rate'),
    ('A = B', 3, 'signed rate'),
    ('A <- B', 3, 'signed rate'),
    ('A + -> B', 5, "expected a species after '+'"),
    ('A -> B +', 9, "expected a species after '+'"),
    ('2A -> B', 2, 'put a space'),
    ('(2)A -> B', 4, 'put a space'),
    ('-2 A -> B', 1, 'coefficient must be positive'),
    ('0 A -> B', 1, 'coefficient must be positive'),
    ('1/0 A -> B', 1, 'divides by zero'),
    ('(1/0) A -> B', 2, 'divides by zero'),
    ('(k A -> B', 6, "missing ')'"),
    ('(k)) A -> B', 4, "unmatched ')'"),
    ('(kk) A -> B', 2, "Did you mean 'k'?"),
    ('(exp(k)) A -> B', 2, 'may use numbers, constants'),
    ('(3 % 2) A -> B', 2, 'may use numbers, constants'),
    ('(True) A -> B', 2, 'may use numbers, constants'),
    (' -> ', 2, 'both sides'),
    ('A B -> C', 1, 'followed by one species'),
])
def test_bad_equation_reports_a_column_without_registering(equation, column, message):
    model = _batch('A', 'B', 'C')
    model.constants['k'] = 1.0
    with pytest.raises(EquationError, match=re.escape(message)) as caught:
        model.add_reaction('R', equation, 'k * A')
    assert caught.value.column == column
    assert str(caught.value).splitlines()[-1] == ' ' * (column + 1) + '^'
    assert model.rates == {}
    assert model.reaction_table().reactions == ()


@pytest.mark.parametrize('equation,error,message', [
    (3, TypeError, 'equation must be'),
    ({}, ValueError, 'mapping is empty'),
    ({'Bx': 1}, ValueError, "Did you mean 'B'?"),
    ({1: 1}, ValueError, 'unknown species'),
    ({'A': True}, TypeError, 'must be a real number or a string'),
    ({'A': float('nan')}, ValueError, 'must be finite'),
    ({'A': float('inf')}, ValueError, 'must be finite'),
    ({'A': 0}, ValueError, 'is zero'),
    ({'A': 'k *'}, ValueError, 'invalid coefficient'),
    ('A + B -> A + B', ValueError, 'changes no species'),
    ('(k) A + B -> B + (k) A', ValueError, 'changes no species'),
])
def test_invalid_mapping_or_zero_net_change(equation, error, message):
    model = _batch('A', 'B')
    model.constants['k'] = 1.0
    with pytest.raises(error, match=re.escape(message)):
        model.add_reaction('R', equation, 'A')


@pytest.mark.parametrize('equation', ('HCO3 -> TIC', {'HCO3': -1, 'TIC': 1}))
def test_equation_rejects_equilibrium_diagnostics(equation):
    model = _batch('TIC')
    model.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.35, 10.33], total='TIC')
    with pytest.raises(ValueError, match="'HCO3' is a diagnostic"):
        model.add_reaction('R', equation, 'TIC')


@pytest.mark.parametrize('name', ('A', 'k', 'exp', 'TIME', '_r', 'class', '1R'))
def test_reaction_name_uses_rate_namespace(name):
    model = _batch('A', 'B')
    model.constants['k'] = 1.0
    with pytest.raises(ValueError, match='rate name|expression name'):
        model.add_reaction(name, 'A -> B', 'A')


def test_name_collisions_guard_both_registration_styles():
    model = _batch('A', 'B')
    model.add_rate('plain', 'A')
    with pytest.raises(ValueError, match='already a rate'):
        model.add_reaction('plain', 'A -> B', 'A')
    with pytest.raises(TypeError, match='rate expression must be a string'):
        model.add_reaction('R', 'A -> B', 1)
    model.add_reaction('R', 'A -> B', 'A')
    with pytest.raises(ValueError, match='belongs to a reaction'):
        model.add_rate('R', '2 * A')
    with pytest.raises(ValueError, match='already a reaction name'):
        model.add_species('R', 0.0)
    del model.rates['R']
    with pytest.raises(ValueError, match='already a reaction'):
        model.add_reaction('R', 'A -> B', '2 * A')


@pytest.mark.parametrize('per', ('aqueous', 'solid', 'A'))
def test_batch_requires_no_carrier(per):
    model = _batch('A', 'B')
    with pytest.raises(ValueError, match='Batch has a single phase; per must be None'):
        model.add_reaction('R', 'A -> B', 'A', per=per)


@pytest.mark.parametrize('equation,per,message', [
    ('A -> S', None, 'A (aqueous); S (solid mass). Pass per=<species>'),
    ('A -> S', 'L', "per='L' is not in the equation"),
    ('A -> S', 'aquous', "Did you mean 'aqueous'?"),
    ('A -> S', 3, 'per must be'),
])
def test_column_rejects_invalid_carrier(equation, per, message):
    model = _column()
    with pytest.raises(ValueError, match=re.escape(message)):
        model.add_reaction('R', equation, 'A', per=per)
    assert not model.rates


def test_phase_alias_requires_a_registered_phase():
    model = Column(1, 0.1, 0.1, 0.01)
    model.add_species('A', theta=0.4, D=0.1, init_conc=1.0)
    model.add_species('S', theta=0.6, D=0.1, init_conc=0.1)
    with pytest.raises(ValueError, match="needs a species declared with phase='solid'"):
        model.add_reaction('R', 'A -> S', 'A', per='solid')
    with pytest.raises(ValueError, match=re.escape('A (theta of A); S (theta of S)')):
        model.add_reaction('R', 'A -> S', 'A')


@pytest.mark.parametrize('streaming', (False, True))
def test_mismatched_capacity_after_registration_raises_and_step_rolls_back(streaming):
    model = _column(streaming=streaming)
    model.add_reaction('R', 'A -> L', '0.5 * A')
    if streaming:
        model.step(model.dt)
        time, before = model.current_time, {n: v.copy() for n, v in model.profiles.items()}
    model.L.theta = 0.9 * model.L.theta
    with pytest.raises(ValueError, match='species with different capacities'):
        if streaming:
            model.step(model.dt)
        else:
            model.solve(verbose=False)
    if streaming:
        assert model.current_time == time
        for name, values in before.items():
            np.testing.assert_array_equal(model.profiles[name], values)


def _flow_column():
    model = Column(1, 0.1, 0.1, 0.01)
    for name in ('A', 'B', 'C'):
        model.add_species(name, theta=0.4, D=0.1, init_conc=1)
    faces = np.r_[model.x[0], (model.x[:-1] + model.x[1:]) / 2, model.x[-1]]
    storage = np.full((model.N, model.time.size), 0.4)
    flux = np.full((model.N + 1, model.time.size - 1), 0.01)
    flow = ColumnWaterFlow(model.x, faces, np.diff(faces), model.time, storage, storage, flux)
    model.set_water_flow(flow, species=('A', 'B'))
    return model


def test_water_flow_reaction_requires_compatible_carriers():
    model = _flow_column()
    with pytest.raises(ValueError, match=r'mixes ColumnWaterFlow species \(A\)'):
        model.add_reaction('mixed', 'A -> C', '0.1 * A')
    model.add_reaction('bound', 'A -> B', '0.1 * A')
    model.solve(verbose=False)
    assert np.all(model.B.concentration[1:-1, -1] > 1)
    model.add_reaction('mixed', 'A -> C', '0.1 * A', per='A')
    with pytest.raises(ValueError, match='cannot involve a species bound to ColumnWaterFlow'):
        model.solve(verbose=False)


def test_converted_reactions_keep_phase_linearity_guard():
    model = _column()
    model.add_reaction('R', 'A -> S', 'A', per='aqueous')
    model.dcdt['S'] = 'R**2'
    with pytest.raises(ValueError, match=r'must enter dcdt.*linearly'):
        model.solve(verbose=False)


@pytest.mark.parametrize('equation,canonical,net,balance', [
    (' 1/4 A + 3 / 4 A -> .5 B + 1/3 B ', '1/4 A + 3/4 A -> .5 B + 1/3 B',
     {'A': '-1', 'B': '5/6'}, {'A': '-R', 'B': '0.8333333333333334 * R', 'C': '0'}),
    ('(0.1 + 0.2) A -> (2**2) B', '(0.1 + 0.2) A -> (2**2) B',
     {'A': '-0.3', 'B': '4'}, {'A': '-0.3 * R', 'B': '4 * R', 'C': '0'}),
    ('((1/9)**(1/2)) A -> B', '((1/9)**(1/2)) A -> B',
     {'A': '-1/3', 'B': '1'}, {'A': '-0.3333333333333333 * R', 'B': 'R', 'C': '0'}),
    ('1e+1 A + (k) C -> 1e-1 B + (k) C', '1e+1 A + (k) C -> 1e-1 B + (k) C',
     {'A': '-10', 'B': '0.1'}, {'A': '-10 * R', 'B': '0.1 * R', 'C': '0'}),
    ({'A': '-(k + 2*v)/k', 'B': np.float32(0.25)}, '((k + 2 * v) / k) A -> 0.25 B',
     {'A': '-((k + 2 * v) / k)', 'B': '0.25'},
     {'A': '-((k + 2 * v) / k) * R', 'B': '0.25 * R', 'C': '0'}),
    ({'A': '-k + v', 'B': '-1/3'}, '1/3 B -> (-k + v) A',
     {'A': '(-k + v)', 'B': '-1/3'}, {'A': '(-k + v) * R', 'B': '-0.3333333333333333 * R', 'C': '0'}),
    ({'A': Fraction(-1, 3), 'B': 0.1}, '1/3 A -> 3602879701896397/36028797018963968 B',
     {'A': '-1/3', 'B': '3602879701896397/36028797018963968'},
     {'A': '-0.3333333333333333 * R', 'B': '0.1 * R', 'C': '0'}),
    ('A -> (k) A + B', 'A -> (k) A + B', {'A': '(-1 + (k))', 'B': '1'},
     {'A': '(-1 + (k)) * R', 'B': 'R', 'C': '0'}),
    ('-> A', '-> A', {'A': '1'}, {'A': 'R', 'B': '0', 'C': '0'}),
    ('A ->', 'A ->', {'A': '-1'}, {'A': '-R', 'B': '0', 'C': '0'}),
])
def test_reaction_table_preserves_equation_and_exact_net_values(equation, canonical, net, balance):
    model = _batch('A', 'B', 'C')
    model.constants.update(k=3, v=7)
    model.add_reaction('R', equation, 'A')
    result = model.reaction_table()
    assert isinstance(result, ReactionTable)
    assert asdict(result.reactions[0]) == {
        'name': 'R', 'equation': canonical, 'rate': 'A', 'per': None, 'stoichiometry': net,
    }
    assert result.balance == balance


def test_reaction_table_order_and_snapshots_before_phase_conversion():
    model = _column()
    assert str(model.reaction_table()).startswith('Reactions: none declared\n\nBalance\n')
    model.add_reaction('Rp', '2 A -> S', 'A', per='aqueous')
    model.add_reaction('Rd', 'S -> 2 A', 'S', per='S')
    model.dcdt['L'] = '-L'
    table = model.reaction_table()
    assert tuple(entry.name for entry in table.reactions) == ('Rp', 'Rd')
    assert table.balance == {'A': '-2 * Rp + 2 * Rd', 'S': 'Rp - Rd', 'L': '-L'}
    assert dict(model.rate_basis) == {'Rp': 'aqueous', 'Rd': 'S'}
    assert '_pml_Q' in model.effective_dcdt()['S']
    assert repr(table) == str(table)
    assert str(table).splitlines()[0] == 'Reactions'
    assert 'dC/dt (before phase conversion)' in str(table)
    assert asdict(pickle.loads(pickle.dumps(table))) == asdict(table)
    table.balance['L'] = '0'
    table.reactions[0].stoichiometry.clear()
    fresh = model.reaction_table()
    assert fresh.balance['L'] == '-L'
    assert fresh.reactions[0].stoichiometry == {'A': '-2', 'S': '1'}


@pytest.mark.parametrize('assign_first', (False, True))
def test_reaction_terms_add_to_editable_derivatives(assign_first):
    model = _batch('A', 'B', ode_method='rk4')
    if assign_first:
        model.dcdt['A'] = '-0.1 * A'
    model.add_reaction('R', '2 A -> B', '0.2 * A')
    if not assign_first:
        model.dcdt['A'] = '-0.1 * A'
    assert model.effective_dcdt()['A'] == '(-0.1 * A) - 2 * R'
    model.dcdt['A'] = '-0.2 * A'
    model.rates['R'] = '0.3 * A'
    model.solve(verbose=False)
    assert model.dcdt == {'A': '-0.2 * A', 'B': '0'}
    assert model.reaction_table().balance['A'] == '(-0.2 * A) - 2 * R'
    assert model.reaction_table().reactions[0].rate == '0.3 * A'
    assert model.A.concentration[0, -1] == pytest.approx(np.exp(-0.8 * 0.1), rel=1e-10)


@pytest.mark.parametrize('kind', ('batch', 'column'))
def test_reset_and_serialization_preserve_declared_reactions(kind):
    model, reactions = _parity_model(kind, 1 if kind == 'batch' else 'lie', 'rk4', 'numpy')
    for name, equation, rate, per in reactions:
        model.add_reaction(name, equation, rate, per=per)
    model.effective_dcdt()
    model.solve(verbose=False)
    copied = copy.deepcopy(model)
    pickled = pickle.loads(pickle.dumps(model))
    model.reset()
    model.solve(verbose=False)
    _assert_same_results(model, copied)
    for restored in (copied, pickled):
        restored.solve(verbose=False)
        _assert_same_results(model, restored)


def _calibrate(declared):
    model = _batch('A', 'B', ode_method='rk4')
    model.constants.update(k=0.3, nu=2.0)
    if declared:
        model.add_reaction('R', '(nu) A -> B', 'k*A')
    else:
        model.rates['R'] = 'k*A'
        model.dcdt.update(A='-(nu) * R', B='R')
    fit = Calibrator(model)
    fit.add_parameter('k', 0.05, 2.0)
    fit.add_parameter('nu', 1.0, 3.0)
    t = np.array([0.02, 0.05, 0.1])
    fit.add_measurement('A', np.exp(-1.5 * 0.8 * t), t)
    fit.add_measurement('B', 1 + (1 - np.exp(-1.5 * 0.8 * t)) / 1.5, t)
    fit.run(method='least_squares')
    return model.constants['k'], model.constants['nu'], fit.error


def test_calibrator_updates_rate_and_stoichiometric_constants():
    result = _calibrate(True)
    assert result == _calibrate(False)
    assert result[:2] == pytest.approx((0.8, 1.5), rel=1e-5)


def _stream_model(streaming):
    model = _column(streaming=streaming, method='batched_stiff', splitting='strang')
    model.add_reaction('R', '2 A -> S', '0.5 * A', per='A')
    return model


def test_streaming_matches_history_and_replays_checkpoint():
    history = _stream_model(False)
    history.solve(verbose=False)
    stream, restored = _stream_model(True), _stream_model(True)
    stream.step(stream.dt)
    with pytest.raises(RuntimeError, match='streaming model structure changed'):
        stream.add_reaction('new_rate', 'A -> L', 'A')
    restored.set_state(pickle.loads(pickle.dumps(stream.get_state())))
    for index in range(2, history.time.size):
        report, replayed = stream.step(stream.dt), restored.step(restored.dt)
        assert report.reaction_amounts == replayed.reaction_amounts
        assert report.inventory_end == replayed.inventory_end
        for name in ('A', 'L', 'S'):
            assert stream.profiles[name].tobytes() == restored.profiles[name].tobytes()
            assert stream.profiles[name].tobytes() == history.species[name].concentration[:, index].tobytes()


def test_orphan_rate_fails_before_integration():
    model = _batch('A', 'B')
    model.add_reaction('R', 'A -> B', 'A')
    del model.rates['R']
    assert model.reaction_table().reactions[0].rate is None
    with pytest.raises(ValueError, match=r"Reaction 'R' has no rate: rates\['R'\] was removed"):
        model.solve(verbose=False)


def test_reaction_rates_participate_in_expression_and_stability_checks():
    model = _batch('A', 'B', ode_method='rk4')
    model.constants['unused'] = 1
    model.add_reaction('R', 'A -> B', '400 * A')
    report = model.check()
    assert report.unused_rates == ()
    assert report.unused_constants == ('unused',)
    reaction = [item for item in report.items if item.quantity == 'reaction_step']
    assert len(reaction) == 1
    assert reaction[0].ok is False
    model.rates['R'] = 'unknown * A'
    with pytest.raises(ExpressionError, match=r"rates\['R'\].*unknown name 'unknown'"):
        model.solve(verbose=False)


def test_to_xarray_annotates_only_declared_reaction_rates():
    pytest.importorskip('xarray')
    model = _batch('A', 'B')
    model.add_reaction('R', 'A -> 2 B', '0.2 * A')
    model.add_rate('plain', '0.1 * B')
    model.dcdt['B'] = '-plain'
    model.solve(verbose=False)
    model.reconstruct_rates()
    data = model.to_xarray()
    assert data['R'].attrs['equation'] == 'A -> 2 B'
    assert data['R'].attrs['expression'] == '0.2 * A'
    assert 'equation' not in data['plain'].attrs
