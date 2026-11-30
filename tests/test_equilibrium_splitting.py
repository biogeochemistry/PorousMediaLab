"""Henry partition mass balance and Column operator splitting."""
import numpy as np
import pytest
from numpy.testing import assert_allclose, assert_array_equal

from porousmedialab.batch import Batch
from porousmedialab.column import Column
from porousmedialab.equilibriumsolver import solve_henry_law

# Coarse grids keep the tests fast; the stability advisory is not under test.
pytestmark = pytest.mark.filterwarnings('ignore:Diffusion stability condition')


def _flux(value=0.0):
    return dict(bc_top_value=value, bc_top_type='flux', bc_bot_value=0, bc_bot_type='flux')


def _co2_column(top_flux=0.0, tend=0.1, dt=0.1, **kwargs):
    col = Column(length=1, dx=0.1, tend=tend, dt=dt, **kwargs)
    col.add_species(theta=0.4, name='CO2_aq', D=0.02, init_conc=1.0, **_flux(top_flux))
    col.add_species(theta=0.1, name='CO2_g', D=0.5, init_conc=0.0, **_flux())
    col.henry_equilibrium('CO2_aq', 'CO2_g', 0.83)
    return col


def _bulk_mass(col, *names):
    weights = np.full(col.N, col.dx)
    weights[[0, -1]] /= 2
    return sum(weights @ (col.species[name]['theta'][:, None] * col.species[name]['concentration'])
               for name in names)


class TestPhaseWeightedHenry:
    def test_column_step_conserves_bulk_mass_with_unequal_theta(self):
        col = _co2_column()
        col.solve(verbose=False)
        mass = _bulk_mass(col, 'CO2_aq', 'CO2_g')
        assert_allclose(mass, mass[0], rtol=1e-14, atol=0)

    @pytest.mark.parametrize('splitting', ['lie', 'strang'])
    def test_column_mass_changes_by_the_boundary_flux(self, splitting):
        col = _co2_column(tend=1.0, dt=0.01, splitting=splitting, ode_method='rk4')
        col.add_species(theta=0.4, name='Reactant', D=0.05, init_conc=1.0, **_flux(0.05))
        col.rates['R'] = '0.4 * Reactant'
        col.dcdt['Reactant'] = '-R'
        col.dcdt['CO2_aq'] = 'R'
        col.solve(verbose=False)
        mass = _bulk_mass(col, 'Reactant', 'CO2_aq', 'CO2_g')
        assert_allclose(mass - mass[0], 0.05 * col.time, rtol=0, atol=1e-13)

    def test_henry_holds_at_a_dirichlet_node(self):
        col = Column(length=1, dx=0.1, tend=0.5, dt=0.05)
        col.add_species(theta=0.4, name='CO2_aq', D=0.02, init_conc=1.0, bc_top_value=0.5,
                        bc_top_type='dirichlet', bc_bot_value=0, bc_bot_type='flux')
        col.add_species(theta=0.1, name='CO2_g', D=0.5, init_conc=0.0, **_flux())
        col.henry_equilibrium('CO2_aq', 'CO2_g', 0.83)
        col.solve(verbose=False)
        aq, gas = col.CO2_aq.concentration[:, 1:], col.CO2_g.concentration[:, 1:]
        assert_allclose(aq, 0.83 * gas, rtol=1e-14, atol=0)

    def test_immobile_sorbed_phase_conserves_mass(self):
        col = Column(length=1, dx=0.1, tend=0.1, dt=0.01)
        col.add_species(theta=0.3, name='FE2', D=0.01, init_conc=1.0, **_flux())
        col.add_species(theta=0.7, name='Fe2sorbed', D=0, init_conc=0.0, **_flux(),
                        int_transport=False)
        col.add_partition_equilibrium('FE2', 'Fe2sorbed', 0.02)
        col.solve(verbose=False)
        mass = 0.3 * col.FE2.concentration + 0.7 * col.Fe2sorbed.concentration
        assert_allclose(mass, 0.3, rtol=1e-14, atol=0)

    @pytest.mark.parametrize('ratio', [0.25, 4.0])
    def test_batch_gas_water_ratio_conserves_mass(self, ratio):
        batch = Batch(tend=0.1, dt=0.01)
        batch.add_species('CO2_aq', 1.0)
        batch.add_species('CO2_g', 0.0)
        batch.add_partition_equilibrium('CO2_aq', 'CO2_g', 0.83, gas_water_ratio=ratio)
        batch.solve(verbose=False)
        aq, gas = batch.CO2_aq.concentration[0], batch.CO2_g.concentration[0]
        assert_allclose(aq + ratio * gas, 1.0, rtol=1e-14, atol=0)
        assert_allclose(aq[1:], 0.83 * gas[1:], rtol=1e-14, atol=0)

    def test_batch_default_keeps_the_equal_volume_partition(self):
        batch = Batch(tend=0.05, dt=0.01)
        batch.add_species('CH4', 1.0)
        batch.add_species('CH4g', 0.25)
        batch.add_partition_equilibrium('CH4', 'CH4g', 1.4e-2)
        batch.solve(verbose=False)
        gas, aq = solve_henry_law(np.array([1.25]), 1.4e-2)
        assert_array_equal(batch.CH4g.concentration[:, -1], gas)
        assert_array_equal(batch.CH4.concentration[:, -1], aq)

    @pytest.mark.parametrize('ratio', [-0.1, np.nan, np.inf, [0.1, 0.2], True, '0.5'])
    def test_invalid_gas_water_ratio_is_rejected(self, ratio):
        with pytest.raises(ValueError, match='gas_water_ratio'):
            Batch(tend=0.1, dt=0.01).add_partition_equilibrium('A', 'B', 0.83, gas_water_ratio=ratio)

    def test_column_rejects_gas_water_ratio(self):
        with pytest.raises(ValueError, match='gas_water_ratio'):
            _co2_column().henry_equilibrium('CO2_aq', 'CO2_g', 0.83, gas_water_ratio=0.25)

    def test_gas_water_ratio_is_stored_only_when_given(self):
        batch = Batch(tend=0.1, dt=0.01)
        batch.add_partition_equilibrium('A', 'B', 0.83)
        batch.henry_equilibrium('C', 'D', 0.83, gas_water_ratio=0)
        assert batch.henry_law_equations == [
            {'aq': 'A', 'gas': 'B', 'Hcc': 0.83},
            {'aq': 'C', 'gas': 'D', 'Hcc': 0.83, 'gas_water_ratio': 0.0}]

    def test_batch_without_headspace_keeps_the_aqueous_concentration(self):
        batch = Batch(tend=0.05, dt=0.01)
        batch.add_species('CO2_aq', 1.0)
        batch.add_species('CO2_g', 0.0)
        batch.add_partition_equilibrium('CO2_aq', 'CO2_g', 0.83, gas_water_ratio=0)
        batch.solve(verbose=False)
        assert_array_equal(batch.CO2_aq.concentration, 1.0)
        assert_allclose(batch.CO2_g.concentration[:, 1:], 1.0 / 0.83, rtol=1e-14, atol=0)

    @pytest.mark.parametrize('Hcc', [0.0, -1.0, np.nan, np.inf])
    def test_invalid_henry_constant_is_rejected_at_registration(self, Hcc):
        with pytest.raises(ValueError, match="Henry's constant"):
            Batch(tend=0.1, dt=0.01).add_partition_equilibrium('A', 'B', Hcc)

    def test_equal_theta_column_matches_the_unweighted_partition(self):
        columns = []
        for partition in (False, True):
            col = Column(length=1, dx=0.1, tend=0.1, dt=0.1)
            col.add_species(theta=0.4, name='CO2_aq', D=0.02,
                            init_conc=1 + np.cos(np.pi * col.x), **_flux(0.05))
            col.add_species(theta=0.4, name='CO2_g', D=0.5, init_conc=0.2, **_flux())
            if partition:
                col.henry_equilibrium('CO2_aq', 'CO2_g', 0.83)
            col.solve(verbose=False)
            columns.append(col)
        transported, partitioned = columns
        gas, aq = solve_henry_law(transported.CO2_aq.concentration[:, 1]
                                  + transported.CO2_g.concentration[:, 1], 0.83)
        assert_array_equal(partitioned.CO2_g.concentration[:, 1], gas)
        assert_array_equal(partitioned.CO2_aq.concentration[:, 1], aq)

    def test_changing_a_boundary_condition_keeps_the_stored_history(self):
        col = _co2_column(tend=0.3, dt=0.1)
        col.integrate_one_timestep(1)
        stored = col.CO2_g.concentration[:, 1].copy()
        col.change_boundary_conditions('CO2_g', 2, 0.0, 'dirichlet', 0, 'flux')
        assert_array_equal(col.CO2_g.concentration[:, 1], stored)
        col.integrate_one_timestep(2)
        assert_allclose(col.CO2_aq.concentration[:, 1:3],
                        0.83 * col.CO2_g.concentration[:, 1:3], rtol=1e-14, atol=0)

    def test_immobile_ion_keeps_the_acid_base_charge_balance(self):
        col = Column(length=1, dx=0.5, tend=0.03, dt=0.01)
        for name, initial in [('HAc', 0.05), ('Ac', 0.05)]:
            col.add_species(theta=1, name=name, D=0.01, init_conc=initial, **_flux())
        col.add_species(theta=1, name='Na', D=0, init_conc=0.05, **_flux(),
                        int_transport=False)
        col.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
        col.add_ion('Na', charge=1)
        col.solve(verbose=False)
        assert_array_equal(col.Na.concentration, 0.05)
        assert_allclose(col.pH.concentration, col.pH.concentration[0, 0], rtol=1e-12, atol=0)


def _henry_aqueous_dirichlet_column(splitting, ode_method, scale=1.0):
    col = Column(length=1, dx=0.05, tend=1, dt=0.025,
                 splitting=splitting, ode_method=ode_method)
    col.add_species(theta=0.3, name='Aaq', D=0.01, init_conc=scale,
                    bc_top_value=scale, bc_top_type='dirichlet',
                    bc_bot_value=0, bc_bot_type='flux')
    col.add_species(theta=0.2, name='Ag', D=0.2, init_conc=0.0, **_flux())
    col.henry_equilibrium('Aaq', 'Ag', 0.5)
    return col


def _freeze_thaw_column(splitting, dt=0.01, ode_method='scipy', gas_initial=0.0,
                        gas_boundary='dirichlet'):
    col = Column(length=1, dx=0.05, tend=0.5, dt=dt,
                 splitting=splitting, ode_method=ode_method)
    col.add_species(theta=0.4, name='TIC', D=0.02, init_conc=0.01, **_flux())
    col.add_species(theta=0.6, name='CO2g', D=0.5, init_conc=gas_initial,
                    bc_top_value=gas_initial, bc_top_type=gas_boundary,
                    bc_bot_value=0, bc_bot_type='flux')
    col.henry_equilibrium('TIC', 'CO2g', 0.166)
    return col


def _set_decay(col, reactant, k):
    col.constants['k'] = k
    col.rates['R'] = f'k * {reactant}'
    col.dcdt[reactant] = '-R'


def _assert_inert_reaction_invariance(make_column, reactant, *mass_species):
    control, reactive = make_column(), make_column()
    _set_decay(reactive, reactant, 0.0)
    control.solve(verbose=False)
    reactive.solve(verbose=False)

    assert_allclose(_bulk_mass(reactive, *mass_species), _bulk_mass(control, *mass_species),
                    rtol=0, atol=1e-13)
    for name, species in control.species.items():
        assert_allclose(reactive.species[name]['concentration'], species['concentration'],
                        rtol=0, atol=3e-12 if name == 'pH' else 1e-12, err_msg=name)


def _acetate_column(splitting):
    col = Column(length=1, dx=0.1, tend=0.1, dt=0.01,
                 splitting=splitting, ode_method='rk4')
    col.add_species(theta=1, name='HAc', D=0.01, init_conc=0.05,
                    bc_top_value=0.05, bc_top_type='dirichlet',
                    bc_bot_value=0, bc_bot_type='flux')
    col.add_species(theta=1, name='Ac', D=0.2, init_conc=0.05, **_flux())
    col.add_species(theta=1, name='Na', D=0.1, init_conc=0.1, **_flux())
    col.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
    col.add_ion('Na', charge=1)
    return col


class TestDirichletInertReactions:
    @pytest.mark.parametrize('splitting', ['lie', 'strang'])
    @pytest.mark.parametrize('ode_method', ['rk4', 'butcher5', 'scipy', 'scipy_sequential'])
    def test_henry_aqueous_dirichlet(self, splitting, ode_method):
        _assert_inert_reaction_invariance(
            lambda: _henry_aqueous_dirichlet_column(splitting, ode_method), 'Aaq', 'Aaq', 'Ag')

    @pytest.mark.parametrize('splitting', ['lie', 'strang'])
    def test_acid_base_dirichlet(self, splitting):
        _assert_inert_reaction_invariance(
            lambda: _acetate_column(splitting), 'HAc', 'HAc', 'Ac')

    @pytest.mark.parametrize('splitting', ['lie', 'strang'])
    def test_freeze_thaw_zero_gas_dirichlet(self, splitting):
        _assert_inert_reaction_invariance(lambda: _freeze_thaw_column(splitting), 'TIC', 'TIC', 'CO2g')


class TestInitialStrangHenry:
    def test_aqueous_dirichlet_is_continuous_at_small_decay_rates(self):
        low = _henry_aqueous_dirichlet_column('strang', 'rk4')
        high = _henry_aqueous_dirichlet_column('strang', 'rk4')
        for col, k in [(low, 1e-15), (high, 1e-14)]:
            _set_decay(col, 'Aaq', k)
            col.solve(verbose=False)
        assert_allclose(high.Aaq.concentration, low.Aaq.concentration, rtol=0, atol=1e-13)
        assert_allclose(high.Ag.concentration, low.Ag.concentration, rtol=0, atol=1e-13)

    @pytest.mark.parametrize('k, dt', [
        (1e-12, 0.01), (1e-11, 0.01), (1e-11, 0.002), (1e-11, 0.001)])
    def test_first_strang_step_stores_aqueous_share_for_negligible_decay(self, k, dt):
        col = _freeze_thaw_column('strang', dt=dt)
        _set_decay(col, 'TIC', k)
        col.integrate_one_timestep(1)

        # The first transport step sees uniform TIC and zero gas. To within
        # O(k * dt), the first stored TIC is the aqueous share of that mass.
        aqueous_fraction = 0.4 * 0.166 / (0.4 * 0.166 + 0.6)
        assert_allclose(col.TIC.concentration[0, 1], 0.01 * aqueous_fraction, rtol=1e-12, atol=0)

    def test_linear_decay_is_invariant_to_concentration_scaling(self):
        scale = 1e-12
        standard = _henry_aqueous_dirichlet_column('strang', 'rk4')
        scaled = _henry_aqueous_dirichlet_column('strang', 'rk4', scale=scale)
        for col in (standard, scaled):
            _set_decay(col, 'Aaq', 1e-3)
            col.solve(verbose=False)
        assert_allclose(scaled.Ag.concentration / scale, standard.Ag.concentration, rtol=0, atol=1e-13)

    def test_unrelated_tracer_decay_does_not_change_henry_pair(self):
        control = _freeze_thaw_column('strang', ode_method='rk4')
        reactive = _freeze_thaw_column('strang', ode_method='rk4')
        for col, k in [(control, 0), (reactive, 1e-9)]:
            col.add_species(theta=0.4, name='O2', D=0.02, init_conc=1.0, **_flux())
            _set_decay(col, 'O2', k)
            col.solve(verbose=False)
        assert reactive.O2.concentration[0, -1] < control.O2.concentration[0, -1]
        assert_array_equal(reactive.TIC.concentration, control.TIC.concentration)
        assert_array_equal(reactive.CO2g.concentration, control.CO2g.concentration)

    @pytest.mark.parametrize('boundary', ['CO2g', 'Temperature'])
    def test_first_step_boundary_update_preserves_zero_decay_invariance(self, boundary):
        gas_initial = 0.005 if boundary == 'CO2g' else 0.0
        control = _freeze_thaw_column('strang', gas_initial=gas_initial)
        reactive = _freeze_thaw_column('strang', gas_initial=gas_initial)
        _set_decay(reactive, 'TIC', 0)
        for col in (control, reactive):
            if boundary == 'CO2g':
                col.change_boundary_conditions('CO2g', 1, 0, 'dirichlet', 0, 'flux')
            else:
                col.add_species(theta=1, name='Temperature', D=0.5, init_conc=5,
                                bc_top_value=5, bc_top_type='dirichlet',
                                bc_bot_value=0, bc_bot_type='flux')
                col.Temperature.bc_top_value = -5
            col.integrate_one_timestep(1)
        assert_allclose(reactive.TIC.concentration[:, 1], control.TIC.concentration[:, 1],
                        rtol=0, atol=1e-15)
        assert_allclose(reactive.CO2g.concentration[:, 1], control.CO2g.concentration[:, 1],
                        rtol=0, atol=1e-15)


class TestLaterStrangBoundaryChanges:
    @pytest.mark.parametrize('initial_bc, initial_gas, thaw', [
        ('flux', 0.0, 2), ('dirichlet', 0.005, 5)])
    @pytest.mark.parametrize('k', [0.0, 2.0])
    def test_freeze_thaw_gas_boundary_preserves_henry_and_half_step_kinetics(
            self, initial_bc, initial_gas, thaw, k):
        control, reactive = [
            _freeze_thaw_column('strang', ode_method='rk4', gas_initial=initial_gas,
                                gas_boundary=initial_bc)
            for _ in range(2)]
        reactive.add_species(theta=1, name='Product', D=0, init_conc=0, **_flux(),
                             int_transport=False)
        reactive.constants['k'] = k
        reactive.rates['R'] = 'k * CO2g'
        reactive.dcdt['Product'] = 'R'

        for col in (control, reactive):
            for i in range(1, len(col.time)):
                if i == thaw:
                    col.change_boundary_conditions('CO2g', i, 0, 'dirichlet', 0, 'flux')
                col.integrate_one_timestep(i)

        assert_allclose(reactive.TIC.concentration, control.TIC.concentration, rtol=0, atol=1e-15)
        assert_allclose(reactive.CO2g.concentration, control.CO2g.concentration, rtol=0, atol=1e-15)
        # Production integrates the gas concentration on each side of transport.
        gas = control.CO2g.concentration[0]
        product = reactive.Product.concentration[0]
        expected = k * reactive.dt / 2 * (gas[thaw - 1] + gas[thaw])
        assert_allclose(product[thaw] - product[thaw - 1], expected, rtol=1e-14, atol=0)

    def test_acid_boundary_change_preserves_zero_decay_invariance(self):
        control, reactive = _acetate_column('strang'), _acetate_column('strang')
        _set_decay(reactive, 'HAc', 0.0)
        for col in (control, reactive):
            for i in range(1, 6):
                if i == 5:
                    col.change_boundary_conditions('HAc', i, 0.03, 'dirichlet', 0, 'flux')
                col.integrate_one_timestep(i)

        assert_allclose(reactive.HAc.concentration[:, 5], control.HAc.concentration[:, 5],
                        rtol=0, atol=1e-15)
        assert_allclose(reactive.pH.concentration[:, 5], control.pH.concentration[:, 5],
                        rtol=0, atol=3e-12)

    @pytest.mark.parametrize('name, value', [('O2', 0.25), ('Temperature', -5.0)])
    def test_non_equilibrated_boundary_change_pins_immediately(self, name, value):
        col = _freeze_thaw_column('strang', ode_method='rk4')
        col.add_species(theta=1, name=name, D=0.02, init_conc=5.0, **_flux())
        _set_decay(col, 'TIC', 2.0)
        col.integrate_one_timestep(1)
        species = col.species[name]
        previous = species.concentration[:, 1].copy()
        expected = previous.copy()
        expected[0] = value

        col.change_boundary_conditions(name, 2, value, 'dirichlet', 0, 'flux')

        assert_array_equal(species.concentration[:, 2], expected)
        assert_array_equal(species.concentration[:, 1], previous)
        assert_array_equal(col.profiles[name], expected)


def test_post_step_lie_boundary_change_pins_stored_henry_profile():
    col = _freeze_thaw_column('lie')
    col.integrate_one_timestep(1)
    col.integrate_one_timestep(2)
    expected = col.CO2g.concentration[:, 2].copy()
    expected[0] = 0.005

    col.change_boundary_conditions('CO2g', 2, 0.005, 'dirichlet', 0, 'flux')

    assert_array_equal(col.CO2g.concentration[:, 2], expected)
    assert_array_equal(col.profiles['CO2g'], expected)


class TestChangeConcentrationProfile:
    def test_unchanged_henry_profile_preserves_the_next_strang_step(self):
        control, updated = [_freeze_thaw_column('strang', ode_method='rk4') for _ in range(2)]
        for col in (control, updated):
            _set_decay(col, 'TIC', 0.0)
            col.integrate_one_timestep(1)

        gas = updated.CO2g.concentration[:, 1].copy()
        updated.change_concentration_profile('CO2g', 2, gas)
        assert_array_equal(updated.CO2g.concentration[:, 2], gas)
        for col in (control, updated):
            col.integrate_one_timestep(2)

        assert_array_equal(updated.CO2g.concentration[:, 2], control.CO2g.concentration[:, 2])
        assert_array_equal(updated.TIC.concentration[:, 2], control.TIC.concentration[:, 2])

    def test_reset_preserves_a_replaced_initial_henry_profile(self):
        col = _freeze_thaw_column('strang', ode_method='rk4')
        initial_gas = np.full(col.N, 0.02)

        col.change_concentration_profile('CO2g', 0, initial_gas)
        col.integrate_one_timestep(1)
        col.reset()

        assert_array_equal(col.CO2g.concentration[:, 0], initial_gas)
        assert_array_equal(col.profiles['CO2g'], initial_gas)


def _production_column(splitting):
    col = Column(length=1, dx=0.1, tend=1.0, dt=0.01, splitting=splitting)
    for name in ('CO2_aq', 'CO2_g'):
        col.add_species(theta=0.4, name=name, D=1e-3, init_conc=0.0, **_flux())
    col.henry_equilibrium('CO2_aq', 'CO2_g', 0.83)
    col.constants['k'] = 100.0
    col.rates['R'] = 'k'
    col.dcdt['CO2_aq'] = 'R'
    return col


def _carbonate_column(splitting):
    col = Column(length=10, dx=0.5, tend=0.2, dt=0.02, ode_method='rk4', splitting=splitting)
    initial = np.where(col.x <= 5, 0.01, 0.0)
    for name, diffusion, concentration in [('H2CO3', 1.0, initial), ('HCO3', 0.3, 0.0),
                                           ('CO3', 0.3, 0.0), ('Na', 1.0, initial)]:
        top = name == 'HCO3'
        col.add_species(theta=1, name=name, D=diffusion, init_conc=concentration,
                        bc_top_value=0.001 if top else 0.0, bc_top_type='dirichlet' if top else 'flux',
                        bc_bot_value=0, bc_bot_type='flux')
    col.add_species(theta=1, name='OM', D=0, init_conc=0.02, **_flux(), int_transport=False)
    col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.35, 10.33], charge=0)
    col.add_ion('Na', charge=1)
    col.constants['k'] = 5.0
    col.rates['R'] = 'k * OM'
    col.dcdt['OM'] = '-R'
    col.dcdt['H2CO3'] = 'R'
    return col


class TestColumnPostStepEquilibrium:
    @pytest.mark.parametrize('splitting', ['lie', 'strang'])
    def test_stored_henry_ratio_with_production(self, splitting):
        col = _production_column(splitting)
        col.solve(verbose=False)
        assert_allclose(col.CO2_aq.concentration[:, 1:], 0.83 * col.CO2_g.concentration[:, 1:],
                        rtol=1e-14, atol=0)

    @pytest.mark.parametrize('splitting', ['lie', 'strang'])
    def test_stored_speciation_with_kinetics(self, splitting):
        col = _carbonate_column(splitting)
        col.solve(verbose=False)
        names = ['H2CO3', 'HCO3', 'CO3']
        species = np.array([col.species[name]['concentration'] for name in names])
        total = species.sum(axis=0)
        acid = col.acid_base_components[0]['pH_object']
        for i in range(col.time.size):
            alpha = np.atleast_2d(acid.alpha(col.pH.concentration[:, i])).T
            assert_allclose(species[:, :, i], total[:, i] * alpha, rtol=0, atol=1e-15)

    def test_initial_strang_half_step_speciates_carbonate_before_transport(self, monkeypatch):
        col = _carbonate_column('strang')
        col.add_species(theta=0.2, name='CO2g', D=0.5, init_conc=0, **_flux())
        col.henry_equilibrium('H2CO3', 'CO2g', 0.83)
        transport = col.transport_integrate
        calls = []
        node = 3

        def check_first_transport(i):
            calls.append(i)
            ph = col.pH.concentration[node, i]
            assert ph < col.pH.concentration[node, 0] - 0.5
            ratio = col.profiles['HCO3'][node] / col.profiles['H2CO3'][node]
            assert_allclose(ratio, 10 ** (ph - 6.35), rtol=1e-12, atol=0)
            assert_array_equal(col.profiles['CO2g'], 0)
            transport(i)

        monkeypatch.setattr(col, 'transport_integrate', check_first_transport)
        col.integrate_one_timestep(1)

        assert calls == [1]
        ph = col.pH.concentration[node, 1]
        assert ph < col.pH.concentration[node, 0] - 0.5
        h2co3 = col.H2CO3.concentration[node, 1]
        hco3 = col.HCO3.concentration[node, 1]
        co3 = col.CO3.concentration[node, 1]
        assert_allclose(hco3 / h2co3, 10 ** (ph - 6.35), rtol=1e-12, atol=0)
        assert_allclose(co3 / hco3, 10 ** (ph - 10.33), rtol=1e-12, atol=0)


def _decay_column(splitting, n, dx=0.02, tend=0.5):
    col = Column(length=1, dx=dx, tend=tend, dt=tend / n, ode_method='rk4', splitting=splitting)
    col.add_species(theta=0.4, name='A', D=0.05, init_conc=0.5 * (1 + np.cos(np.pi * col.x)),
                    bc_top_value=1.0, bc_top_type='dirichlet', bc_bot_value=0, bc_bot_type='flux')
    col.constants['k'] = 5.0
    col.rates['R'] = 'k * A * A'
    col.dcdt['A'] = '-R'
    col.solve(verbose=False)
    return col.A.concentration[:, -1]


class TestSplittingOrder:
    @pytest.mark.parametrize('splitting, dx, low, high', [
        ('lie', 0.02, 0.9, 1.15), ('strang', 0.02, 1.9, 2.1), ('strang', 0.005, 1.9, 2.1)])
    def test_observed_temporal_order(self, splitting, dx, low, high):
        reference = _decay_column(splitting, 1024, dx=dx)
        errors = [np.max(np.abs(_decay_column(splitting, n, dx=dx) - reference))
                  for n in (16, 32, 64)]
        orders = np.log2(np.divide(errors[:-1], errors[1:]))
        assert np.all((orders > low) & (orders < high)), orders

    @pytest.mark.parametrize('splitting', ['godunov', 'STRANG', None])
    def test_invalid_splitting_is_rejected(self, splitting):
        with pytest.raises(ValueError, match='splitting'):
            Column(length=1, dx=0.1, tend=1, dt=0.1, splitting=splitting)
        col = Column(length=1, dx=0.1, tend=1, dt=0.1)
        with pytest.raises(ValueError, match='splitting'):
            col.splitting = splitting
        assert col.splitting == 'lie'

    @pytest.mark.parametrize('ode_method', ['rk4', 'butcher5', 'scipy', 'scipy_sequential'])
    def test_strang_solves_again_after_rate_reconstruction(self, ode_method):
        col = Column(length=1, dx=0.1, tend=0.4, dt=0.1, ode_method=ode_method,
                     splitting='strang')
        col.add_species(theta=1, name='A', D=0.01, init_conc=1.0, **_flux())
        col.constants['k'] = 2.0
        col.rates['R'] = 'k * A'
        col.dcdt['A'] = '-R'
        if ode_method in ('scipy', 'scipy_sequential'):
            last = col.time.size - 1
            for i in range(1, last):
                col.integrate_one_timestep(i)
            col.reconstruct_rates()
            reconstructed = col.A.rates.copy()
            col.integrate_one_timestep(last)
            assert_array_equal(col.A.rates, reconstructed)
        else:
            col.solve(verbose=False)
        first = col.A.concentration.copy()
        col.reconstruct_rates()
        col.solve(verbose=False)
        assert_array_equal(col.A.concentration, first)

    def test_strang_without_reactions_matches_lie(self):
        runs = []
        for splitting in ('lie', 'strang'):
            col = _carbonate_column(splitting)
            col.rates.clear()
            col.dcdt['OM'] = col.dcdt['H2CO3'] = '0'
            col.solve(verbose=False)
            runs.append({name: sp['concentration'] for name, sp in col.species.items()})
        for name, concentration in runs[0].items():
            assert_array_equal(runs[1][name], concentration)

    def test_strang_step_rates_cover_both_reaction_half_steps(self):
        col = Column(length=1, dx=0.1, tend=0.5, dt=0.1, ode_method='rk4', splitting='strang')
        col.add_species(theta=1, name='A', D=0, init_conc=1.0, **_flux(), int_transport=False)
        col.constants['k'] = 2.0
        col.rates['R'] = 'k * A'
        col.dcdt['A'] = '-R'
        col.solve(verbose=False)
        change = np.diff(col.A.concentration, axis=1) / col.dt
        assert_allclose(col.A.rates[:, 1:], change, rtol=1e-12, atol=0)
        assert_allclose(col.estimated_rates['R'][:, :-1], -change, rtol=1e-12, atol=0)
        expected = np.broadcast_to(np.exp(-2 * col.time), col.A.concentration.shape)
        assert_allclose(col.A.concentration, expected, rtol=2e-6, atol=0)

    def test_strang_second_half_reaction_uses_post_transport_equilibrium(self):
        col = Column(length=1, dx=0.1, tend=0.1, dt=0.1, ode_method='rk4', splitting='strang')
        initial_aq = 1 + 0.5 * np.cos(np.pi * col.x)
        col.add_species(theta=0.4, name='Aaq', D=0.02, init_conc=initial_aq, **_flux())
        col.add_species(theta=0.1, name='Ag', D=0.5, init_conc=2 * initial_aq, **_flux())
        col.add_species(theta=1, name='P', D=0, init_conc=0, **_flux(), int_transport=False)
        col.henry_equilibrium('Aaq', 'Ag', 0.5)
        col.rates['R'] = 'Aaq'
        col.dcdt['P'] = 'R'
        col.solve(verbose=False)

        # Production leaves Aaq and Ag unchanged during each reaction half step.
        # The final Aaq is therefore the equilibrated input to the second half.
        expected = (initial_aq + col.Aaq.concentration[:, 1]) * col.dt / 2
        assert_allclose(col.P.concentration[:, 1], expected, rtol=1e-14, atol=0)
