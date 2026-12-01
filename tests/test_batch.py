"""Tests for Batch reactor (0D) module."""

import pytest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from porousmedialab.batch import Batch
from porousmedialab.lab import NumericalInstabilityError
from porousmedialab.saver import load_dict_from_hdf5


def test_solve_wraps_floating_point_error_and_cleans_up_time(monkeypatch):
    batch = Batch(tend=0.03, dt=0.01)
    batch.add_species('C', init_conc=1.0)
    integrate = Batch.integrate_one_timestep

    def fail_on_second_step(self, i):
        if i == 2:
            assert 'TIME' in self.species and 'TIME' in self.dcdt
            np.array([0.0]) / np.array([0.0])
        else:
            integrate(self, i)

    monkeypatch.setattr(Batch, 'integrate_one_timestep', fail_on_second_step)
    with pytest.raises(NumericalInstabilityError, match='Numerical instability') as caught:
        batch.solve(verbose=False)

    assert isinstance(caught.value.__cause__, FloatingPointError)
    assert 'TIME' not in batch.species
    assert 'TIME' not in batch.dcdt
    assert 'TIME' not in batch.profiles


class TestBatchInitialization:
    """Tests for Batch class initialization."""

    def test_init_inherits_from_lab(self):
        """Batch should properly inherit from Lab."""
        batch = Batch(tend=1.0, dt=0.01)
        assert batch.tend == 1.0
        assert batch.dt == 0.01
        assert hasattr(batch, 'time')

    def test_init_sets_n_to_one(self):
        """Batch should have N=1 (0-dimensional)."""
        batch = Batch(tend=1.0, dt=0.01)
        assert batch.N == 1

    def test_init_accepts_ode_method(self):
        """Batch should store the requested ODE method."""
        batch = Batch(tend=1.0, dt=0.01, ode_method='rk4')
        assert batch.ode_method == 'rk4'

    def test_time_array_correct_length(self):
        """Time array should have correct number of points."""
        batch = Batch(tend=1.0, dt=0.01)
        expected_length = int(1.0 / 0.01) + 1
        assert len(batch.time) == expected_length


class TestBatchAddSpecies:
    """Tests for adding species to Batch."""

    def test_add_species_creates_entry(self):
        """add_species should create species in dict."""
        batch = Batch(tend=1.0, dt=0.01)
        batch.add_species(name='A', init_conc=1.0)
        assert 'A' in batch.species

    def test_add_species_sets_initial_concentration(self):
        """add_species should set correct initial concentration."""
        batch = Batch(tend=1.0, dt=0.01)
        batch.add_species(name='A', init_conc=5.0)
        assert_allclose(batch.species['A']['concentration'][0, 0], 5.0)

    def test_add_species_creates_concentration_array(self):
        """Species should have concentration array of correct shape."""
        batch = Batch(tend=1.0, dt=0.01)
        batch.add_species(name='A', init_conc=1.0)
        # Shape should be (N, time_steps)
        assert batch.species['A']['concentration'].shape == (1, len(batch.time))

    def test_add_species_initializes_profile(self):
        """add_species should initialize profile."""
        batch = Batch(tend=1.0, dt=0.01)
        batch.add_species(name='A', init_conc=3.0)
        assert_allclose(batch.profiles['A'], [3.0])

    def test_add_species_sets_default_dcdt(self):
        """add_species should set dcdt to '0' by default."""
        batch = Batch(tend=1.0, dt=0.01)
        batch.add_species(name='A', init_conc=1.0)
        assert batch.dcdt['A'] == '0'

    def test_add_species_int_transport_false(self):
        """Batch species should have int_transport=False."""
        batch = Batch(tend=1.0, dt=0.01)
        batch.add_species(name='A', init_conc=1.0)
        assert batch.species['A']['int_transport'] is False

    def test_add_multiple_species(self):
        """Should be able to add multiple species."""
        batch = Batch(tend=1.0, dt=0.01)
        batch.add_species(name='A', init_conc=1.0)
        batch.add_species(name='B', init_conc=2.0)
        batch.add_species(name='C', init_conc=0.0)
        assert len(batch.species) == 3


class TestBatchSimpleReactions:
    """Tests for simple reaction simulations."""

    def test_first_order_decay(self):
        """Test first-order decay: dA/dt = -k*A."""
        batch = Batch(tend=1.0, dt=0.001)
        batch.add_species(name='A', init_conc=1.0)
        batch.constants['k'] = 1.0
        batch.rates['R'] = 'k * A'
        batch.dcdt['A'] = '-R'

        batch.solve(verbose=False)

        # Analytical: A(t) = A0 * exp(-k*t) = exp(-1) at t=1
        expected = np.exp(-1.0)
        actual = batch.species['A']['concentration'][0, -1]
        assert_allclose(actual, expected, rtol=0.01)

    def test_rk4_solver_dispatch(self):
        """Batch should route rk4 through the explicit solver."""
        batch = Batch(tend=1.0, dt=0.001, ode_method='rk4')
        batch.add_species(name='A', init_conc=1.0)
        batch.constants['k'] = 1.0
        batch.rates['R'] = 'k * A'
        batch.dcdt['A'] = '-R'

        batch.solve(verbose=False)

        assert_allclose(
            batch.species['A']['concentration'][0, -1],
            np.exp(-1.0),
            rtol=0.01)

    def test_scipy_solver_supports_documented_math_functions(self):
        """Default SciPy-generated expressions should expose documented math functions."""
        batch = Batch(tend=0.01, dt=0.01)
        batch.add_species(name='A', init_conc=1.0)
        batch.rates['R'] = 'exp(-A)'
        batch.dcdt['A'] = '-R'

        batch.solve(verbose=False)

        assert batch.species['A']['concentration'][0, -1] < 1.0

    def test_zero_order_production(self):
        """Test zero-order production: dA/dt = k."""
        batch = Batch(tend=1.0, dt=0.001)
        batch.add_species(name='A', init_conc=0.0)
        batch.constants['k'] = 2.0
        batch.rates['R'] = 'k'
        batch.dcdt['A'] = 'R'

        batch.solve(verbose=False)

        # Analytical: A(t) = k*t = 2*1 = 2 at t=1
        expected = 2.0
        actual = batch.species['A']['concentration'][0, -1]
        assert_allclose(actual, expected, rtol=0.01)

    def test_mass_conservation(self):
        """Test mass conservation in A -> B reaction."""
        batch = Batch(tend=1.0, dt=0.001)
        batch.add_species(name='A', init_conc=1.0)
        batch.add_species(name='B', init_conc=0.0)
        batch.constants['k'] = 1.0
        batch.rates['R'] = 'k * A'
        batch.dcdt['A'] = '-R'
        batch.dcdt['B'] = 'R'

        batch.solve(verbose=False)

        # A + B should be conserved
        total_init = 1.0 + 0.0
        total_final = (batch.species['A']['concentration'][0, -1] +
                       batch.species['B']['concentration'][0, -1])
        assert_allclose(total_final, total_init, rtol=0.001)


class TestBatchMichaelisMenten:
    """Tests for Michaelis-Menten kinetics."""

    def test_michaelis_menten_saturated(self):
        """At high S, rate should approach Vmax."""
        batch = Batch(tend=0.1, dt=0.0001)
        batch.add_species(name='S', init_conc=100.0)  # High substrate
        batch.add_species(name='P', init_conc=0.0)
        batch.constants['Vmax'] = 10.0
        batch.constants['Km'] = 1.0
        batch.rates['R'] = 'Vmax * S / (Km + S)'
        batch.dcdt['S'] = '-R'
        batch.dcdt['P'] = 'R'

        batch.solve(verbose=False)

        # At S >> Km, dS/dt approx = -Vmax
        # S(t) approx = S0 - Vmax*t = 100 - 10*0.1 = 99
        expected_S = 100.0 - 10.0 * 0.1
        actual_S = batch.species['S']['concentration'][0, -1]
        assert_allclose(actual_S, expected_S, rtol=0.05)


class TestBatchHenryEquilibrium:
    """Tests for Henry's Law equilibrium in batch."""

    def test_henry_equilibrium_partitioning(self):
        """Test that Henry equilibrium partitions correctly."""
        batch = Batch(tend=0.1, dt=0.001)
        batch.add_species(name='O2_aq', init_conc=1.0)
        batch.add_species(name='O2_gas', init_conc=0.0)
        batch.henry_equilibrium('O2_aq', 'O2_gas', Hcc=1.0)

        batch.solve(verbose=False)

        # With Hcc=1, should split equally
        aq_final = batch.species['O2_aq']['concentration'][0, -1]
        gas_final = batch.species['O2_gas']['concentration'][0, -1]
        assert_allclose(aq_final, gas_final, rtol=0.01)
        assert_allclose(aq_final + gas_final, 1.0, rtol=0.01)


class TestBatchAccessSpecies:
    """Tests for accessing species data."""

    def test_dot_notation_access(self):
        """Species should be accessible via batch.species_name."""
        batch = Batch(tend=1.0, dt=0.01)
        batch.add_species(name='O2', init_conc=1.0)
        assert batch.O2 is not None
        assert 'concentration' in batch.O2

    def test_concentration_via_dot_notation(self):
        """Concentration should be accessible via dot notation."""
        batch = Batch(tend=1.0, dt=0.01)
        batch.add_species(name='O2', init_conc=5.0)
        assert_allclose(batch.O2['concentration'][0, 0], 5.0)


class TestBatchPlotMethods:
    """Tests that plot methods exist (smoke tests)."""

    def test_has_plot_method(self):
        """Batch should have plot methods defined."""
        batch = Batch(tend=1.0, dt=0.01)
        assert hasattr(batch, 'plot')
        assert hasattr(batch, 'plot_profiles')
        assert hasattr(batch, 'plot_fractions')
        assert hasattr(batch, 'plot_rates')


class TestBatchAcidBase:
    """Tests for acid-base equilibrium in Batch."""

    def test_create_acid_base_system(self):
        """create_acid_base_system should add pH species."""
        batch = Batch(tend=0.1, dt=0.001)
        batch.add_species(name='HAc', init_conc=0.1)
        batch.add_species(name='Ac', init_conc=0.0)
        batch.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)

        batch.create_acid_base_system()

        assert 'pH' in batch.species

    def test_acid_base_update_concentrations_redistributes_by_alpha(self):
        """acid_base_update_concentrations should split each component's total
        across its species by the speciation fractions at the current pH, store
        alpha (Batch allocates an alpha field), and leave neutral ions
        unchanged. Snapshot from the pre-refactor implementation (N=1)."""
        batch = Batch(tend=0.02, dt=0.01)
        batch.add_species(name='HAc', init_conc=0.1)
        batch.add_species(name='Ac', init_conc=0.0)
        batch.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
        batch.add_species(name='Na', init_conc=0.05)
        batch.add_ion(name='Na', charge=1)
        batch.create_acid_base_system()

        i = 1
        batch.species['pH']['concentration'][:, i] = 4.76  # pH == pKa
        batch.species['HAc']['concentration'][:, i] = 0.08
        batch.species['Ac']['concentration'][:, i] = 0.02
        batch.species['Na']['concentration'][:, i] = 0.05
        batch.acid_base_update_concentrations(i)

        assert_allclose(batch.species['HAc']['concentration'][:, i], [0.05])
        assert_allclose(batch.species['Ac']['concentration'][:, i], [0.05])
        assert_allclose(batch.species['Na']['concentration'][:, i], [0.05])
        assert_allclose(batch.species['HAc']['alpha'][:, i], [0.5])
        assert_allclose(batch.species['Ac']['alpha'][:, i], [0.5])
        assert_allclose(batch.species['Na']['alpha'][:, i], [1.0])

    def test_solve_end_to_end_acid_base_speciation(self):
        """End-to-end: Batch.solve() with an acid-base system runs the real
        dispatch (pre_run -> acid_base_equilibrium_solve -> inherited
        acid_base_update_concentrations) and yields pH-consistent speciation
        with a conserved total. Guards the unified base method through solve()."""
        batch = Batch(tend=0.05, dt=0.01)
        batch.add_species(name='HAc', init_conc=0.08)
        batch.add_species(name='Ac', init_conc=0.02)
        batch.add_acid(['HAc', 'Ac'], pKa=[4.76], charge=0)
        batch.add_species(name='Na', init_conc=0.05)
        batch.add_ion(name='Na', charge=1)
        batch.create_acid_base_system()
        batch.solve(verbose=False)

        pH = batch.species['pH']['concentration'][0, -1]
        HAc = batch.species['HAc']['concentration'][0, -1]
        Ac = batch.species['Ac']['concentration'][0, -1]
        # pH was actually solved (moved off the default 7.0 toward the buffer)
        assert pH < 6.0
        # total acetate conserved (redistribution only, no reactions)
        assert_allclose(HAc + Ac, 0.10, rtol=1e-6)
        # neutral ion untouched
        assert_allclose(batch.species['Na']['concentration'][0, -1], 0.05,
                        rtol=1e-9)
        # speciation consistent with solved pH (Henderson-Hasselbalch)
        ratio = 10.0 ** (pH - 4.76)
        assert_allclose(HAc, 0.10 / (1.0 + ratio), rtol=1e-6)
        assert_allclose(Ac, 0.10 * ratio / (1.0 + ratio), rtol=1e-6)
        # Batch stores alpha; fractions sum to 1
        assert_allclose(batch.species['HAc']['alpha'][0, -1]
                        + batch.species['Ac']['alpha'][0, -1], 1.0, rtol=1e-9)

    def test_acid_base_update_concentrations_polyprotic(self):
        """A diprotic acid (3 species) exercises the np.atleast_2d(...)[:, idx]
        mapping for a wider 1-D alpha vector at N=1. At pH == pKa1 the first two
        species are equal and the third is ~0. Snapshot from pre-refactor."""
        batch = Batch(tend=0.02, dt=0.01)
        for nm in ('H2CO3', 'HCO3', 'CO3'):
            batch.add_species(name=nm, init_conc=0.03)
        batch.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.35, 10.33], charge=0)
        batch.create_acid_base_system()

        i = 1
        batch.species['pH']['concentration'][:, i] = 6.35  # == pKa1
        for nm in ('H2CO3', 'HCO3', 'CO3'):
            batch.species[nm]['concentration'][:, i] = 0.03
        batch.acid_base_update_concentrations(i)

        assert_allclose(batch.species['H2CO3']['concentration'][:, i],
                        [0.044997644084114226])
        assert_allclose(batch.species['HCO3']['concentration'][:, i],
                        [0.044997644084114226])
        assert_allclose(batch.species['CO3']['concentration'][:, i],
                        [4.711831771550963e-06])
        assert_allclose(sum(batch.species[nm]['concentration'][0, i]
                            for nm in ('H2CO3', 'HCO3', 'CO3')), 0.09, rtol=1e-6)
        assert_allclose(sum(batch.species[nm]['alpha'][0, i]
                            for nm in ('H2CO3', 'HCO3', 'CO3')), 1.0, rtol=1e-9)


class TestBatchReset:
    """Tests for resetting batch simulation."""

    def test_reset_restores_initial(self):
        """Reset should restore initial concentrations for re-run."""
        batch = Batch(tend=0.1, dt=0.001)
        batch.add_species(name='A', init_conc=1.0)
        batch.constants['k'] = 1.0
        batch.rates['R'] = 'k * A'
        batch.dcdt['A'] = '-R'

        batch.solve(verbose=False)
        final_first_run = batch.species['A']['concentration'][0, -1]

        batch.reset()
        batch.solve(verbose=False)
        final_second_run = batch.species['A']['concentration'][0, -1]

        assert_allclose(final_first_run, final_second_run, rtol=0.001)


class TestBatchRegistration:
    def test_negative_start_time_is_forwarded_and_used_by_time_species(self):
        batch = Batch(tend=-0.5, dt=0.1, tstart=-1)
        batch.add_species('A', 0, allow_negative=True)
        batch.dcdt['A'] = 'TIME'

        batch.solve(verbose=False)

        assert_allclose(batch.time[[0, -1]], [-1, -0.5])
        assert_allclose(batch.species['A']['concentration'][0, -1], -0.375, atol=0.001)
        assert 'TIME' not in batch.species

    @pytest.mark.parametrize('name', ['1A', 'class', '_A'])
    def test_invalid_species_name_is_rejected(self, name):
        batch = Batch(tend=1, dt=0.1)
        with pytest.raises(ValueError, match='Invalid species name'):
            batch.add_species(name, 1)
        assert not batch.species

    @pytest.mark.parametrize(
        'name', ['np', 't', 'y', 'dydt', 'y_2d', 'dydt_2d', 'conc_2d', 'len', 'range', 'TIME']
    )
    def test_reserved_species_name_is_rejected(self, name):
        batch = Batch(tend=1, dt=0.1, ode_method='scipy_sequential')
        with pytest.raises(ValueError, match='reserved by the solver'):
            batch.add_species(name, 1)
        assert not batch.species

    def test_attribute_collision_warns_and_duplicate_cannot_overwrite(self):
        batch = Batch(tend=1, dt=0.1)
        with pytest.warns(UserWarning, match='shadows') as warnings:
            batch.add_species('N', 3)
        assert warnings[0].filename == __file__
        with pytest.raises(ValueError, match='already'):
            batch.add_species('N', 10)
        assert batch.N == 1
        assert batch.species['N']['init_conc'] == 3


class TestBatchTimeReconstruction:
    """Rates and dcdt that use TIME reconstruct and save after solve()."""

    @pytest.mark.parametrize('method',
                             ['scipy', 'scipy_sequential', 'rk4', 'butcher5'])
    def test_time_rate_matches_time_grid(self, tmp_path, method):
        batch = Batch(tend=0.5, dt=0.05, ode_method=method, tstart=-0.5)
        batch.add_species('A', 1.0)
        batch.constants['k'] = 2.0
        batch.rates['R'] = 'k * TIME**2 * A'
        batch.dcdt['A'] = '-R'
        batch.solve(verbose=False)
        first_run = batch.species['A']['concentration'].copy()
        batch.reconstruct_rates()
        batch.solve(verbose=False)

        batch.reconstruct_rates()
        batch.reconstruct_rates()

        assert_array_equal(batch.species['A']['concentration'], first_run)
        expected = 2.0 * batch.time**2 * first_run[0]
        assert_allclose(batch.estimated_rates['R'][0], expected, rtol=1e-12, atol=0)
        for registry in (batch.species, batch.dcdt, batch.profiles):
            assert 'TIME' not in registry
        path = str(tmp_path / 'time.h5')
        batch.save_results_in_hdf5(path)
        assert list(load_dict_from_hdf5(path)['concentrations']) == ['A']

    @pytest.mark.parametrize('method, rtol', [
        ('scipy', 1e-3), ('scipy_sequential', 1e-2),
        ('rk4', 1e-9), ('butcher5', 1e-9)])
    def test_time_in_dcdt_without_rates_saves(self, tmp_path, method, rtol):
        batch = Batch(tend=0.5, dt=0.05, ode_method=method)
        batch.add_species('A', 1.0)
        batch.dcdt['A'] = '-TIME * A'
        batch.solve(verbose=False)
        path = str(tmp_path / 'time_dcdt.h5')

        batch.save_results_in_hdf5(path)

        loaded = load_dict_from_hdf5(path)
        assert list(loaded['concentrations']) == ['A']
        assert loaded['estimated_rates'] == {}
        assert_allclose(loaded['concentrations']['A'][0, -1], np.exp(-0.125),
                        rtol=rtol)

    @pytest.mark.parametrize('method', ['scipy', 'scipy_sequential'])
    def test_reconstruction_during_a_run_keeps_the_solver_time(self, method):
        batch = Batch(tend=0.5, dt=0.05, ode_method=method)
        batch.add_species('A', 1.0)
        batch.rates['R'] = 'TIME * A'
        batch.dcdt['A'] = '-R'
        for i in range(1, 6):
            batch.integrate_one_timestep(i)

        batch.reconstruct_rates()
        for i in range(6, len(batch.time)):
            batch.integrate_one_timestep(i)

        assert 'TIME' in batch.species
        assert_allclose(batch.species['A']['concentration'][0, -1],
                        np.exp(-0.125), rtol=1e-2)
