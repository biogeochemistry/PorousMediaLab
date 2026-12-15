"""Conservation, compatibility and lifecycle contracts for phase-aware rates."""

import copy
from functools import lru_cache
import json
from pathlib import Path
import pickle
import re

import numpy as np
import pytest

from porousmedialab import Batch, Column
from porousmedialab.desolver import ReactionFallbackWarning
from tests.test_column_water_flow import _flow
from tests.test_streaming_step import METHODS, assert_bits, assert_closure


EXAMPLES = Path(__file__).resolve().parent / 'fixtures' / 'legacy_examples'
MANUAL_DERIVATIVES = {
    'Calcite-Gypsum precipitation': {
        'CaCO3': 'R_pre_CaCO3/CF - R_dis_CaCO3',
        'Ca': '-R_pre_CaCO3 + R_dis_CaCO3*CF - R_pre_CaSO4 + R_dis_CaSO4*CF',
        'CO3': '-R_pre_CaCO3 + R_dis_CaCO3*CF',
        'CaSO4': 'R_pre_CaSO4/CF - R_dis_CaSO4',
        'SO4': '-R_pre_CaSO4 + R_dis_CaSO4*CF',
    },
    'Freeze-Thaw': {
        'OM': '-R1-R2',
        'O2': '-R1-R8',
        'FeOH3': '-4*R2+R8/CF',
        'Fe2': '-R8+4*R2*CF',
        'TIC': 'R1+R2*CF',
    },
}
EXAMPLES_DERIVATIVES = {
    'Calcite-Gypsum precipitation': {
        'CaCO3': 'R_pre_CaCO3 / _pml_F - R_dis_CaCO3',
        'Ca': '-R_pre_CaCO3 + R_dis_CaCO3 * _pml_F - R_pre_CaSO4 + R_dis_CaSO4 * _pml_F',
    },
    'Freeze-Thaw': {
        'FeOH3': '-4 * R2 + R8 / _pml_F',
        'Fe2': '4 * (R2 * _pml_F) - R8',
        'TIC': 'R1 + R2 * _pml_F',
    },
}


@lru_cache(maxsize=2)
def notebook_cells(case):
    notebook = json.loads((EXAMPLES / f'Column - {case}.ipynb').read_text())
    return [''.join(cell['source']) for cell in notebook['cells'] if cell['cell_type'] == 'code']


class ManualRateColumn(Column):
    def add_reaction(self, name, equation, rate, *, per=None):
        # The manual comparison supplies its own derivatives and phase factors.
        self.rates[name] = rate


def notebook_setup(case, method='scipy', splitting='lie', steps=100, *, manual=False):
    model_type = ManualRateColumn if manual else Column

    def column(length, dx, tend, dt, **kwargs):
        if steps is not None:
            tend = round(steps * dt, 10)
        return model_type(length, dx, tend, dt, ode_method=method, splitting=splitting, **kwargs)

    scope = {'np': np, 'Column': column}
    for source in notebook_cells(case)[1:]:
        if 'ftc.solve(' in source or 'ftc.integrate_one_timestep(' in source:
            break
        exec(source, scope)
    model = scope['ftc']
    if manual:
        model.rates.update(dict(model.rates))
        model.constants['CF'] = (1 - scope['phi']) / scope['phi']
        model.dcdt.update(MANUAL_DERIVATIVES[case])
    return scope, source


def assert_history_bits(actual, expected):
    for name in expected.species:
        for field in ('concentration', 'rates'):
            assert_bits(actual.species[name][field], expected.species[name][field])
    assert_bits(actual.estimated_rates, expected.estimated_rates)


@pytest.mark.parametrize('case', MANUAL_DERIVATIVES)
@pytest.mark.parametrize('method', ('scipy', 'batched_stiff'))
def test_notebook_parity(case, method, splitting='lie', steps=100):
    models = []
    for manual in (True, False):
        scope, source = notebook_setup(case, method, splitting, steps, manual=manual)
        exec(source, scope)
        model = scope['ftc']
        model.reconstruct_rates()
        models.append(model)
    assert_history_bits(models[1], models[0])
    if method == 'batched_stiff':
        assert models[1].reaction_solver_stats.fallback_calls == 0


@pytest.mark.parametrize('case', EXAMPLES_DERIVATIVES)
def test_notebook_effective_form_does_not_change_user_derivatives(case):
    scope, _ = notebook_setup(case)
    model = scope['ftc']
    original = dict(model.dcdt)
    compiled = model.effective_dcdt()
    assert {name: compiled[name] for name in EXAMPLES_DERIVATIVES[case]} == EXAMPLES_DERIVATIVES[case]
    assert model.dcdt == original
    compiled.clear()
    assert model.effective_dcdt()
    if case == 'Freeze-Thaw':
        assert 'R1' not in model.rate_basis
        assert all(not model.species[name]['int_transport'] for name in ('OM', 'FeOH3'))


def exchange_column(method='scipy', splitting='lie', *, density=None, streaming=False,
                    theta=None, initial=None, control=None, tstart=0):
    width = 0.0025
    model = Column(10, 0.1, tstart + 100 * width, width, ode_method=method,
                   splitting=splitting, streaming=streaming, tstart=tstart)
    phi = 0.7 + 0.2 * np.exp(-0.5 * model.x) if theta is None else theta
    solid = 'S' if density is None else 'S_m'
    if initial is None:
        initial = {'A': 1 + np.exp(-model.x), solid: 0.2}
    model.add_species(phi, 'A', 1, initial['A'], 0, 'flux', 0, 'flux', phase='aqueous')
    model.add_species(1 - phi, solid, init_conc=initial[solid], mobile=False,
                      phase='solid', density=density)
    model.dcdt.update(A='-Rp + Rd', **{solid: 'Rp - Rd'})
    if control:
        model.rates.update(Rp='0.8*A', Rd=f'0.4*{solid}')
        if control == 'mean':
            model.constants['CF'] = (1 - phi.mean()) / phi.mean()
            model.dcdt.update(A='-Rp + Rd*CF', **{solid: 'Rp/CF - Rd'})
    else:
        model.add_rate('Rp', '0.8*A')
        model.add_rate('Rd', f'0.4*{solid}', per='solid' if density is None else solid)
    return model, solid


@pytest.mark.parametrize('method,splitting', [(m, 'lie') for m in METHODS] + [('scipy', 'strang')])
@pytest.mark.parametrize('density', (None, 2.65))
def test_variable_porosity_conserves_bulk_inventory(method, splitting, density):
    model, solid = exchange_column(method, splitting, density=density)
    model.solve(verbose=False)
    inventory = model.inventory('A') + model.inventory(solid)
    np.testing.assert_allclose(inventory, inventory[0], rtol=1e-13, atol=0)
    if method == 'batched_stiff':
        assert model.reaction_solver_stats.fallback_calls == 0


@pytest.mark.parametrize('control,min_drift', [('mean', 1e-4), ('none', 0.01)])
def test_wrong_conversions_have_measurable_inventory_drift(control, min_drift):
    model, solid = exchange_column(control=control)
    model.solve(verbose=False)
    inventory = model.inventory('A') + model.inventory(solid)
    assert np.max(np.abs(inventory / inventory[0] - 1)) > min_drift


def test_transport_preserves_mass_and_flux_under_change_of_concentration_units():
    models = []
    for density in (None, 2.65):
        model = Column(1, 0.1, 0.2, 0.01, w=0.1)
        theta = 0.2 + 0.1 * model.x
        model.add_species(theta, 'S', 0.08, (1.3 + model.x) / (density or 1.0),
                          0.2, 'total_flux', 0, 'flux', phase='solid', density=density)
        model.solve(verbose=False)
        models.append(model)
    volume, mass = models
    np.testing.assert_allclose(mass.S.concentration * 2.65, volume.S.concentration, rtol=1e-13, atol=0)
    np.testing.assert_allclose(mass.inventory('S'), volume.inventory('S'), rtol=1e-13, atol=0)
    for name, value in vars(volume.boundary_flux('S')).items():
        np.testing.assert_allclose(getattr(mass.boundary_flux('S'), name), value, rtol=1e-13, atol=1e-15)
    for estimate_flux in ('estimate_flux_at_top', 'estimate_flux_at_bottom'):
        mass_flux, volume_flux = (getattr(col, estimate_flux)('S') for col in (mass, volume))
        np.testing.assert_allclose(mass_flux, volume_flux, rtol=1e-13, atol=1e-15)


def test_partition_uses_mass_capacity():
    model = Column(1, 0.25, 0.25, 0.25)
    model.add_species(0.7, 'A', init_conc=1, phase='aqueous', mobile=False)
    density = np.linspace(2, 3, model.N)
    model.add_species(0.3, 'S', init_conc=0, phase='solid', density=density, mobile=False)
    model.add_partition_equilibrium('A', 'S', 2)
    model.solve(verbose=False)
    np.testing.assert_allclose(model.A.concentration[:, -1], 0.7 / (0.7 + 0.15 * density))
    np.testing.assert_allclose(model.S.concentration[:, -1], model.A.concentration[:, -1] / 2)
    np.testing.assert_allclose(model.inventory('A') + model.inventory('S'), 0.7, rtol=1e-13)


@pytest.mark.parametrize('expr', [
    '-4*R2 + R8', 'x1/x2*R8 - R2/4', '(R1 + R2)*0.5', '-(R1)', 'k*O2*R1',
])
def test_linear_rate_uses_are_accepted(expr):
    scope, _ = notebook_setup('Freeze-Thaw')
    model = scope['ftc']
    model.add_rate('R1', model.rates['R1'], per='solid')
    target = 'FeOH3' if 'R8' in expr else 'Fe2'
    model.dcdt[target] = expr
    assert '_pml_F' in model.effective_dcdt()[target]


@pytest.mark.parametrize('expr', ['R8**2', 'R1*R8', '1/R8', 'exp(R8)',
                                  'where(O2 > 0, R8, 0)', 'R1/R8'])
def test_nonlinear_rate_uses_are_rejected(expr):
    scope, _ = notebook_setup('Freeze-Thaw')
    model = scope['ftc']
    model.add_rate('R1', model.rates['R1'], per='aqueous')
    model.dcdt['FeOH3'] = expr
    with pytest.raises(ValueError, match=r"Rate 'R[18]' \(per='aqueous'\) must enter dcdt\['FeOH3'\] linearly"):
        model.effective_dcdt()
    assert model.dcdt['FeOH3'] == expr


@pytest.mark.parametrize('kwargs,message', [
    ({'phase': 'gas'}, "phase must be 'aqueous', 'solid' or None, got 'gas'"),
    ({'density': 2}, "density requires phase='solid'"),
    ({'phase': 'aqueous', 'density': 2}, "density requires phase='solid'"),
    *(({'phase': 'solid', 'density': value}, 'density must be a positive finite scalar')
      for value in (0, -1, np.inf, np.nan, True, 2 + 0j, '2', [2], [[2] * 5])),
])
def test_invalid_species_declarations_do_not_register_species(kwargs, message):
    model = Column(1, 0.25, 0.25, 0.25)
    with pytest.raises(ValueError, match=re.escape(message)):
        model.add_species(0.7, 'A', init_conc=1, mobile=False, **kwargs)
    assert 'A' not in model.species and 'A' not in model.profiles and 'A' not in model.dcdt


def test_shared_phase_theta_is_validated_on_registration_and_material_edits():
    model = Column(1, 0.25, 0.25, 0.25)
    model.add_species(0.7, 'A', 0.1, 1, 0, 'flux', 0, 'flux', phase='aqueous')
    message = "Species 'B' has phase 'aqueous' but its theta differs from 'A'; species of one phase share theta"
    with pytest.raises(ValueError, match=re.escape(message)):
        model.add_species(0.6, 'B', init_conc=1, mobile=False, phase='aqueous')
    assert 'B' not in model.species
    model.add_species(0.7, 'B', init_conc=1, mobile=False, phase='aqueous')
    model.B.theta[0] = 0.6
    with pytest.raises(ValueError, match=re.escape(message)):
        model.template_AL_AR('A')


def test_density_is_a_read_only_float64_copy():
    model = Column(1, 0.25, 0.25, 0.25)
    original = np.full(model.N, 2.5, dtype=np.float32)
    model.add_species(0.3, 'S', init_conc=1, mobile=False, phase='solid', density=original)
    original[:] = 0
    assert_bits(model.S.density, np.full(model.N, 2.5))
    with pytest.raises(ValueError, match='read-only'):
        model.S.density[0] = 3


@pytest.mark.parametrize('name', ['add_rate', 'rate_basis', 'effective_dcdt'])
def test_species_named_after_new_rate_attributes_warns(name):
    model = Batch(1, 0.25)
    with pytest.warns(UserWarning, match=f"Species {name!r} shadows a model attribute"):
        model.add_species(name, 0)
    assert model.species[name].concentration[0, 0] == 0


def test_invalid_rate_inputs_leave_the_old_expression_and_basis():
    model, _ = exchange_column()
    model.constants['k'] = 1
    model.functions['helper'] = 'A'
    model.add_water_diagnostics()
    for name in ('1R', '_hidden', 'class', 'A', 'OH', 'k', 'helper', 'exp'):
        with pytest.raises(ValueError):
            model.add_rate(name, 'A')
    with pytest.raises(TypeError, match='rate expression must be a string'):
        model.add_rate('Rp', 1)
    with pytest.raises(ValueError, match="registered species, got 'aqeous'. Did you mean 'aqueous'"):
        model.add_rate('Rp', 'A', per='aqeous')
    with pytest.raises(ValueError, match='registered species'):
        model.add_rate('Rp', 'A', per=['aqueous'])
    assert model.rates == {'Rp': '0.8*A', 'Rd': '0.4*S'}
    assert model.rate_basis == {'Rp': 'aqueous', 'Rd': 'solid'}


def test_missing_anchor_fails_before_integrating():
    model = Column(1, 0.25, 0.25, 0.25)
    model.add_species(0.3, 'S', init_conc=1, phase='solid', mobile=False)
    model.add_rate('R', '0.3')
    model.dcdt['S'] = 'R'
    with pytest.raises(ValueError, match="Rate 'R' is declared per='aqueous' but no species has phase='aqueous'"):
        model.solve(verbose=False)
    np.testing.assert_array_equal(model.S.concentration[:, 1], 0)


@pytest.mark.parametrize('namespace', ['constants', 'functions', 'rates'])
def test_generated_factors_cannot_shadow_user_names(namespace):
    model, _ = exchange_column()
    model.effective_dcdt()
    getattr(model, namespace)['_pml_F'] = '0.1'
    with pytest.raises(ValueError, match="Generated phase factor '_pml_F' collides"):
        model.solve(verbose=False)


def test_streaming_constant_cannot_shadow_a_live_factor():
    model, solid = exchange_column('batched_stiff', streaming=True)
    model.step(0.0025)
    checkpoint = model.get_state()
    model.constants['_pml_F'] = 1.0
    with pytest.raises(ValueError, match="Generated phase factor '_pml_F' collides"):
        model.step(0.0025)
    assert_bits(model.get_state(), checkpoint)
    del model.constants['_pml_F']
    assert_conservative_report(model.step(0.0025), solid)


def test_water_flow_rejects_mass_storage_and_phase_conversion():
    model = Column(1, 0.25, 0.25, 0.25)
    model.add_species(0.7, 'A', 0.1, 1, 0, 'flux', 0, 'flux', phase='aqueous')
    model.add_species(0.3, 'S', 0.1, 1, 0, 'flux', 0, 'flux', phase='solid', density=2.65)
    flow = _flow(model, 0)
    with pytest.raises(ValueError, match="Species 'S' has density and cannot be bound to ColumnWaterFlow"):
        model.set_water_flow(flow, species='S')
    assert model.water_flow is None
    model.set_water_flow(flow, species='A')
    for target, per in [('S', 'aqueous'), ('S', 'A'), ('A', 'S')]:
        model.add_rate('R', 'A', per=per)
        model.dcdt[target] = 'R'
        with pytest.raises(ValueError, match='conversion.*cannot involve a species bound to ColumnWaterFlow'):
            model.effective_dcdt()
        model.dcdt[target] = '0'


@pytest.mark.parametrize('rate,expression,per,target', [
    ('R1', 'B', 'B', 'S'),
    ('R2', 'S', 'solid', 'B'),
])
def test_water_flow_rejects_conversion_via_a_shared_phase(rate, expression, per, target):
    model = Column(1, 0.25, 0.25, 0.25)
    model.add_species(0.7, 'A', 0.1, 1, 0, 'flux', 0, 'flux', phase='aqueous')
    model.add_species(0.7, 'B', init_conc=1, phase='aqueous', mobile=False)
    model.add_species(0.3, 'S', init_conc=1, phase='solid', mobile=False)
    model.set_water_flow(_flow(model, 0), species='A')
    model.add_rate(rate, expression, per=per)
    model.dcdt[target] = rate
    with pytest.raises(ValueError, match='conversion.*cannot involve a species bound to ColumnWaterFlow'):
        model.solve(verbose=False)
    np.testing.assert_array_equal(model.species[target].concentration[:, 1], 0)


def test_converted_batched_jacobian_matches_central_differences():
    model, _ = exchange_column('batched_stiff', density=2.65)
    model.pre_run_methods()
    program = model._batched_program()[1]
    nodes = np.array([0, 27, 56, 100])
    state = np.array([model.profiles[name][nodes] for name in model.species])
    constants = model._expression_constants()
    _, jac = program.rhs_jac(state, constants, nodes)
    numeric = np.empty_like(jac)
    for j in range(len(state)):
        delta = np.zeros_like(state)
        delta[j] = 1e-5
        plus = program.rhs(state + delta, constants, nodes)
        minus = program.rhs(state - delta, constants, nodes)
        numeric[:, :, j] = ((plus - minus) / 2e-5).T
    np.testing.assert_allclose(jac, numeric, rtol=1e-6, atol=1e-9)


def test_batched_fallback_uses_converted_derivatives():
    scipy, solid = exchange_column(density=2.65)
    batched, _ = exchange_column('batched_stiff', density=2.65)
    for model in (scipy, batched):
        model.dcdt[solid] += ' + 0*t'
    with pytest.warns(FutureWarning, match='Use TIME for model time'):
        scipy.solve(verbose=False)
    with pytest.warns(FutureWarning, match='Use TIME for model time'), \
            pytest.warns(ReactionFallbackWarning, match='unsupported_expression'):
        batched.solve(verbose=False)
    assert batched.reaction_solver_stats.fallback_calls == batched.reaction_solver_stats.calls
    assert_history_bits(batched, scipy)


@pytest.mark.parametrize('n', [1, 6])
def test_batch_registration_has_no_conversion(n):
    models = []
    for basis in ('plain', 'aqueous', None):
        model = Batch(1, 0.125, N=n)
        model.add_species('A', np.linspace(1, 2, n))
        if basis == 'plain':
            model.rates['R'] = '0.2 * A'
        else:
            model.add_rate('R', '0.2 * A', per=basis)
        with pytest.raises(ValueError, match="Batch has a single phase; per must be 'aqueous' or None"):
            model.add_rate('R', '0.3 * A', per='A')
        assert model.rate_basis == ({'R': basis} if basis == 'aqueous' else {})
        model.dcdt['A'] = '-R'
        model.solve(verbose=False)
        model.reconstruct_rates()
        models.append(model)
    for model in models[1:]:
        assert_history_bits(model, models[0])


def test_rate_basis_is_live_read_only_and_plain_reassignment_clears_it():
    model, _ = exchange_column()
    view = model.rate_basis
    with pytest.raises(TypeError):
        view['Rp'] = 'solid'
    model.add_rate('Rp', 'A', per='A')
    assert view['Rp'] == 'A' and model.rates['Rp'] == 'A'
    assert tuple(view) == ('Rp', 'Rd')
    model.rates['Rp'] = 'A'
    assert 'Rp' not in view
    model.add_rate('Rd', 'S', per=None)
    assert not view
    assert model.effective_dcdt() == model.dcdt


def assert_conservative_report(report, solid):
    assert_closure(report, fourier=0.25)
    np.testing.assert_allclose(report.reaction_amounts['A'] + report.reaction_amounts[solid], 0,
                               rtol=0, atol=1e-13)


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
@pytest.mark.parametrize('density', [None, 2.65])
def test_streaming_material_changes_match_a_fresh_model(splitting, density):
    options = dict(method='batched_stiff', splitting=splitting, streaming=True)
    model, solid = exchange_column(**options, density=density)
    initial_report = model.step(0.0025)
    assert_conservative_report(initial_report, solid)
    program = model._batched_program()[1]
    phi = model.A.theta.copy()
    if density is None:
        phi = phi - 0.05
        model.A.theta[:] = phi
        model.species[solid].theta[:] = 1 - phi
    else:
        density = np.linspace(2.1, 2.8, model.N)
        model.species[solid].density = density
    initial = {name: model.profiles[name].copy() for name in ('A', solid)}
    fresh, _ = exchange_column(**options, theta=phi, density=density, initial=initial,
                               tstart=initial_report.t1)
    for width in (0.00125, 0.0025, 0.000625):
        actual, expected = model.step(width), fresh.step(width)
        assert_conservative_report(actual, solid)
        for key in ('inventory_start', 'inventory_end', 'reaction_amounts', 'top_flux', 'bottom_flux'):
            assert_bits(getattr(actual, key), getattr(expected, key))
        assert_bits(model.profiles, fresh.profiles)
    assert model._batched_program()[1] is program


@pytest.mark.parametrize('refresh,args', [('effective_dcdt', ()), ('template_AL_AR', ('A',))])
@pytest.mark.parametrize('field', ['theta', 'density'])
def test_streaming_material_revert_after_explicit_refresh(refresh, args, field):
    density = 2.65 if field == 'density' else None
    model, solid = exchange_column('batched_stiff', density=density, streaming=True)
    solid_entry = model.species[solid]
    material = model.A if field == 'theta' else solid_entry
    initial = material[field].copy()
    model.step(0.0025)

    def assert_factors():
        factors = model._phase_bindings
        assert_bits(factors['_pml_F'], solid_entry.theta / model.A.theta)
        if density is not None:
            capacity = solid_entry.theta * solid_entry.density
            assert_bits(factors['_pml_Q_S_m__aqueous'], capacity / model.A.theta)
            assert_bits(factors['_pml_Q_aqueous__S_m'], model.A.theta / capacity)

    assert_factors()
    material[field] = initial * 0.85
    getattr(model, refresh)(*args)
    assert_factors()
    material[field] = initial
    assert_conservative_report(model.step(0.0025), solid)
    assert_factors()


def test_streaming_material_revert_after_partial_refresh_failure():
    model, solid = exchange_column('batched_stiff', density=2.65, streaming=True)
    model.step(0.0025)
    first, second, *_ = model._phase_bindings.values()
    expected_first, expected_second = first.copy(), second.copy()
    theta = model.A.theta.copy()
    model.A.theta[:] = 0.85 * theta

    second.flags.writeable = False
    try:
        with pytest.raises(ValueError, match='read-only'):
            model.effective_dcdt()
        assert not np.array_equal(first, expected_first)
        assert_bits(second, expected_second)
    finally:
        second.flags.writeable = True

    model.A.theta[:] = theta
    report = model.step(0.0025)
    assert_conservative_report(report, solid)
    assert_bits(first, expected_first)
    bulk_change = sum(report.inventory_end.values()) - sum(report.inventory_start.values())
    assert abs(bulk_change) <= 1e-13


@pytest.mark.parametrize('change', ['rate_basis', 'phase', 'density'])
def test_streaming_phase_structure_change_requires_reset(change):
    model, _ = exchange_column(streaming=True)
    model.step(0.0025)
    checkpoint = model.get_state()
    if change == 'rate_basis':
        with pytest.raises(RuntimeError, match='streaming model structure changed'):
            model.add_rate('Rp', model.rates['Rp'], per='solid')
        model.rates['Rp'] = model.rates['Rp']
    elif change == 'phase':
        model.S.phase = None
    else:
        model.S.density = 2.65
    with pytest.raises(RuntimeError, match=r'streaming model structure changed. Call reset\(\) before stepping'):
        model.step(0.0025)
    with pytest.raises(ValueError, match='state does not match this streaming model'):
        model.set_state(checkpoint)


def test_plain_rates_are_bitwise_equal_with_or_without_phase_declarations():
    models = []
    for declared in (False, True):
        model = Column(1, 0.1, 0.125, 0.015625, ode_method='batched_stiff')
        model.add_species(0.7, 'A', 0.1, 1, 0, 'flux', 0, 'flux',
                          phase='aqueous' if declared else None)
        model.add_species(0.3, 'S', init_conc=0.1, mobile=False, phase='solid' if declared else None)
        model.rates['R'] = '0.5 * A'
        model.dcdt.update(A='-R', S='R')
        model.solve(verbose=False)
        model.reconstruct_rates()
        models.append(model)
    assert_history_bits(models[1], models[0])


@pytest.mark.parametrize('method', ['scipy_sequential', 'batched_stiff'])
@pytest.mark.parametrize('copy_model', [copy.deepcopy, lambda model: pickle.loads(pickle.dumps(model))],
                         ids=['deepcopy', 'pickle'])
def test_saved_model_rebuilds_bindings_after_theta_edit(method, copy_model):
    model, solid = exchange_column(method, density=2.65)
    model.solve(verbose=False)
    restored = copy_model(model)
    assert restored.rate_basis == model.rate_basis and not restored.species[solid].density.flags.writeable
    theta = model.A.theta - 0.1
    restored.A.theta[:] = theta
    restored.species[solid].theta[:] = 1 - theta
    restored.template_AL_AR('A')
    restored.template_AL_AR(solid)
    fresh, _ = exchange_column(method, theta=theta, density=2.65)
    for col in (restored, fresh):
        col.solve(verbose=False)
        col.reconstruct_rates()
    assert_history_bits(restored, fresh)


def test_pre_430_column_pickle_restores_boundary_budget():
    model = Column(1, 0.25, 0.25, 0.25)
    model.add_species(0.7, 'A', init_conc=1, mobile=False)
    del model.A['_boundary_history'], model.A['_boundary_pending']

    restored = pickle.loads(pickle.dumps(model))
    assert tuple(vars(restored.boundary_flux('A', 0)).values()) == (0.0,) * 4
    restored.integrate_one_timestep(1)
    assert tuple(vars(restored.boundary_flux('A', 1)).values()) == (0.0,) * 4
    np.testing.assert_array_equal(restored.A.concentration[:, 1], 1)


def test_column_restores_attribute_and_slot_state():
    model = Column(1, 0.25, 0.25, 0.25, w=0.125)
    attributes = model.__getstate__()
    slots = {'w': attributes.pop('w')}

    restored = Column.__new__(Column)
    restored.__setstate__((attributes, slots))
    assert restored.w == 0.125
    assert_bits(restored.x, model.x)


def test_streaming_pickle_refreshes_stale_phase_factors():
    model, solid = exchange_column('batched_stiff', density=2.65, streaming=True)
    model.step(0.0025)
    control = pickle.loads(pickle.dumps(model))
    theta = model.A.theta.copy()
    signature = model._last_phase_material
    model.A.theta[:] = 0.85 * theta
    model.effective_dcdt()
    model.A.theta[:] = theta
    # Emulate a saved cache whose signature describes the restored material.
    model._last_phase_material = signature

    restored = pickle.loads(pickle.dumps(model))
    report = restored.step(0.0025)
    assert_conservative_report(report, solid)
    assert_bits(report, control.step(0.0025))
    assert_bits(restored.profiles, control.profiles)
