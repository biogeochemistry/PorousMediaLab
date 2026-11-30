"""Tests for equilibrium solver (Henry's Law)."""

import pytest
import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

from porousmedialab.equilibriumsolver import (
    solve_henry_law,
    solve_partition_equilibrium,
)


class TestHenryLaw:
    """Tests for Henry's Law equilibrium solver."""

    def test_equal_partitioning(self):
        """When Hcc=1, gas and aqueous concentrations should be equal."""
        total_conc = np.array([2.0, 4.0, 6.0])
        Hcc = 1.0
        gas, aq = solve_henry_law(total_conc, Hcc)

        # With Hcc=1: g = totC/(1+1) = totC/2, a = totC - g = totC/2
        assert_allclose(gas, total_conc / 2)
        assert_allclose(aq, total_conc / 2)

    def test_mass_conservation(self):
        """Total concentration should be conserved after partitioning."""
        total_conc = np.array([1.0, 2.5, 5.0, 10.0])
        Hcc = 0.5
        gas, aq = solve_henry_law(total_conc, Hcc)

        assert_allclose(gas + aq, total_conc)

    def test_high_henry_constant(self):
        """High Hcc means most stays in aqueous phase."""
        total_conc = np.array([10.0])
        Hcc = 100.0
        gas, aq = solve_henry_law(total_conc, Hcc)

        # g = totC/(1+100) = totC/101, most remains in aqueous
        assert gas[0] < aq[0]
        assert_allclose(gas, total_conc / 101, rtol=1e-10)

    def test_low_henry_constant(self):
        """Low Hcc means most goes to gas phase."""
        total_conc = np.array([10.0])
        Hcc = 0.01
        gas, aq = solve_henry_law(total_conc, Hcc)

        # g = totC/(1+0.01), most goes to gas
        assert gas[0] > aq[0]
        expected_gas = total_conc / 1.01
        assert_allclose(gas, expected_gas, rtol=1e-10)

    def test_scalar_input(self):
        """Verify solver works with scalar inputs."""
        total_conc = 5.0
        Hcc = 2.0
        gas, aq = solve_henry_law(total_conc, Hcc)

        expected_gas = 5.0 / 3.0  # 5/(1+2)
        expected_aq = 5.0 - expected_gas
        assert_allclose(gas, expected_gas)
        assert_allclose(aq, expected_aq)

    def test_zero_concentration(self):
        """Zero total concentration should give zero for both phases."""
        total_conc = np.array([0.0, 0.0])
        Hcc = 1.0
        gas, aq = solve_henry_law(total_conc, Hcc)

        assert_allclose(gas, [0.0, 0.0])
        assert_allclose(aq, [0.0, 0.0])


class TestInputValidation:
    """Tests for input validation in Henry's Law solver."""

    def test_solve_henry_law_raises_on_invalid_constant(self):
        """Non-positive Henry's constants are unphysical and must raise
        ValueError (covers the old -1 division-by-zero case and 0)."""
        total_conc = np.array([1.0, 2.0, 3.0])
        for bad in (-1, 0, -0.5):
            with pytest.raises(ValueError, match="must be positive"):
                solve_henry_law(total_conc, HenryC=bad)


class TestSolvePartitionEquilibrium:
    """Bulk-mass-conserving partition between two phases."""

    def test_conserves_bulk_mass_with_unequal_phase_fractions(self):
        c_aq = np.array([1.0, 0.3, 0.0, 2.5])
        c_gas = np.array([0.0, 0.2, 2.0, 1e-3])
        theta_aq = np.array([0.4, 0.3, 0.2, 0.05])
        theta_gas = np.array([0.1, 0.25, 0.5, 0.9])

        aq, gas = solve_partition_equilibrium(c_aq, c_gas, 0.83, theta_aq, theta_gas)

        assert_allclose(theta_aq * aq + theta_gas * gas, theta_aq * c_aq + theta_gas * c_gas,
                        rtol=1e-14, atol=0)
        assert_allclose(aq, 0.83 * gas, rtol=1e-14, atol=0)

    def test_equal_phase_fractions_match_solve_henry_law_bitwise(self):
        rng = np.random.default_rng(66)
        c_aq, c_gas = rng.random(50), rng.random(50)
        theta = np.full(50, 0.37)

        aq, gas = solve_partition_equilibrium(c_aq, c_gas, 0.83, theta, theta)

        expected_gas, expected_aq = solve_henry_law(c_aq + c_gas, 0.83)
        assert_array_equal(gas, expected_gas)
        assert_array_equal(aq, expected_aq)

    def test_zero_gas_fraction_leaves_the_aqueous_phase_unchanged(self):
        aq, gas = solve_partition_equilibrium(np.array([1.0, 1.0]), np.array([5.0, 0.0]), 2.0,
                                              theta_aq=0.5, theta_gas=np.array([0.0, 0.5]))
        assert_allclose(aq, [1.0, 2.0 / 3.0], rtol=1e-14)
        assert_allclose(gas, [0.5, 1.0 / 3.0], rtol=1e-14)

    def test_depth_varying_henry_constant(self):
        Hcc = np.array([0.5, 1.0, 2.0])
        aq, gas = solve_partition_equilibrium(np.ones(3), np.zeros(3), Hcc, 0.4, 0.1)
        assert_allclose(aq, Hcc * gas, rtol=1e-14)
        assert_allclose(0.4 * aq + 0.1 * gas, 0.4, rtol=1e-14)

    def test_accepts_concentration_sequences_with_scalar_fractions(self):
        aq, gas = solve_partition_equilibrium([1.0, 2.0], (0.0, 1.0), 0.5, 0.4, 0.1)
        assert_allclose(aq, [2 / 3, 1.5], rtol=1e-14, atol=0)
        assert_allclose(gas, [4 / 3, 3], rtol=1e-14, atol=0)

    @pytest.mark.parametrize('kwargs, match', [
        (dict(Hcc=0.0), "Henry's constant"), (dict(Hcc=-1.0), "Henry's constant"),
        (dict(Hcc=np.nan), "Henry's constant"), (dict(Hcc=np.inf), "Henry's constant"),
        (dict(Hcc=np.array([1.0, 0.0])), "Henry's constant"),
        (dict(Hcc=[]), "Henry's constant"), (dict(Hcc=True), "Henry's constant"),
        (dict(Hcc='0.83'), "Henry's constant"), (dict(Hcc=1 + 0j), "Henry's constant"),
        (dict(Hcc=np.array([1 + 0j])), "Henry's constant"),
        (dict(theta_aq=0.0), 'theta_aq'), (dict(theta_aq=np.array([0.4, -0.1])), 'theta_aq'),
        (dict(theta_aq=np.nan), 'theta_aq'), (dict(theta_gas=-0.1), 'theta_gas'),
        (dict(theta_gas=np.inf), 'theta_gas'), (dict(theta_gas=False), 'theta_gas'),
        (dict(theta_gas=np.array([0.1, 0.2, 0.3])), 'broadcast'),
    ])
    def test_rejects_invalid_inputs(self, kwargs, match):
        args = dict(c_aq=np.ones(2), c_gas=np.zeros(2), Hcc=0.83, theta_aq=0.4, theta_gas=0.1)
        args.update(kwargs)
        with pytest.raises(ValueError, match=match):
            solve_partition_equilibrium(**args)
