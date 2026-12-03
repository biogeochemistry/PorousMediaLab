"""Contracts for charge balance on transported or reacting totals."""

import copy
import pickle

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
import pytest

from porousmedialab import Batch, Column
from tests.physics_helpers import freshwater_pks, mass_action_fractions


_SCALE = 1e-3
_CARBONATE = ('CO2', 'HCO3', 'CO3')
_SULFIDE = ('H2S', 'HS')
_AMMONIUM = ('NH4', 'NH3')


def _history(lab, name):
    return getattr(lab, name).concentration


def _check_diagnostics(lab, total, names, pka):
    pH = _history(lab, 'pH')
    pka = np.asarray(pka)
    if pka.ndim == 2:
        pka = pka[:, None, :]
    fractions = mass_action_fractions(pH, pka)
    expected = _history(lab, total)[..., None] * fractions
    actual = np.stack([_history(lab, name) for name in names], axis=-1)
    assert_allclose(actual, expected, rtol=1e-10, atol=0)
    assert_allclose(actual.sum(axis=-1), _history(lab, total),
                    rtol=4 * np.finfo(float).eps, atol=0)
    for name, fraction in zip(names, np.moveaxis(fractions, -1, 0)):
        assert_allclose(lab.diagnostics[name].alpha, fraction, rtol=1e-10, atol=0)
        assert lab.diagnostics[name].total == total


def test_batch_totals_diagnostics_conserve_mass_and_use_model_units():
    lab = Batch(0.1, 0.1)
    pkw, carbonate, ammonium, sulfide = freshwater_pks(5)
    components = [
        ('DIC', 2.0, _CARBONATE, carbonate, 0),
        ('TNH4', 1.0, _AMMONIUM, ammonium, 1),
        ('TH2S', 0.5, _SULFIDE, sulfide, 0),
    ]
    for name, concentration, forms, pka, charge in components:
        lab.add_species(name, concentration)
        lab.add_acid(forms, pka, charge=charge, total=name)
    lab.add_species('Bg', -0.5)
    lab.add_background_charge('Bg')
    lab.add_water_diagnostics()
    lab.set_acid_base_constants(pKw=pkw, conc_to_molar=_SCALE)
    lab.solve(verbose=False)
    for name, _, forms, pka, _ in components:
        _check_diagnostics(lab, name, forms, pka)
    h = 10.0**(-_history(lab, 'pH'))
    assert_allclose(_history(lab, 'H'), h / _SCALE, rtol=1e-10, atol=0)
    assert_allclose(_history(lab, 'OH'), 10.0**(-pkw) / (h * _SCALE), rtol=1e-10, atol=0)
    assert_array_equal(_history(lab, 'Bg'), [[-0.5, -0.5]])


def _column(*, totals=True, method='scipy', splitting='lie', max_temp=30):
    lab = Column(1.0, 0.02, 0.4, 0.01, w=0.5, ode_method=method,
                 splitting=splitting, rtol=1e-9, atol=1e-13)
    for name, spread, init, inflow in (
        ('DIC', 1.0, 2.0 + 0.5 * lab.x, 2.0),
        ('Bg', 1.0, 0.2 - 0.6 * lab.x, 0.3),
        ('Ca2', 0.8, 1.0, 1.0),
        ('TH2S', 1.0, 0.05 + 0.1 * lab.x, 0.05),
        ('O2', 2.0, 0.1 + 0.2 * (1 - lab.x), 0.25),
    ):
        lab.add_species(1.0, name, spread, init, inflow, 'dirichlet', 0.0, 'flux',
                        allow_negative=(name == 'Bg' and not totals))
    if totals:
        pkw, carbonate, _, sulfide = freshwater_pks(np.linspace(0, max_temp, lab.N))
        lab.add_acid(_CARBONATE, carbonate, total='DIC')
        lab.add_acid(_SULFIDE, sulfide, total='TH2S')
        lab.add_ion('Ca2', 2, read_only=True)
        lab.add_background_charge('Bg')
        lab.add_water_diagnostics()
        lab.set_acid_base_constants(pKw=pkw, conc_to_molar=_SCALE)
    return lab


def _enable_sulfide_reaction(lab):
    lab.constants['k'] = 50.0
    lab.rates['R'] = 'k * O2 * HS'
    lab.dcdt['TH2S'] = '-R'
    lab.dcdt['O2'] = '-2 * R'


def _check_column_balance(lab):
    h, oh = _history(lab, 'H'), _history(lab, 'OH')
    calcium, bg = 2 * _history(lab, 'Ca2'), _history(lab, 'Bg')
    anions = _history(lab, 'HCO3') + 2 * _history(lab, 'CO3') + _history(lab, 'HS')
    charge = h - oh + calcium + bg - anions
    scale = h + oh + calcium + abs(bg) + 2 * _history(lab, 'DIC') + _history(lab, 'TH2S')
    assert np.max(np.abs(charge) / scale) <= 1e-10


@pytest.mark.filterwarnings('error::porousmedialab.desolver.ReactionFallbackWarning')
@pytest.mark.parametrize('max_temp', [25, 30])
def test_column_reactions_preserve_node_balance_and_agree_across_backends(max_temp):
    models = {
        method: _column(method=method, max_temp=max_temp)
        for method in ('scipy', 'scipy_sequential', 'batched_stiff')
    }
    for lab in models.values():
        _enable_sulfide_reaction(lab)
        lab.solve(verbose=False)
        _check_column_balance(lab)
    for method in ('scipy_sequential', 'batched_stiff'):
        for name in ('DIC', 'TH2S', 'O2', 'pH'):
            assert_allclose(_history(models[method], name), _history(models['scipy'], name),
                            rtol=0, atol=1e-8)
    stats = models['batched_stiff'].reaction_solver_stats
    assert stats.fallback_calls == 0
    assert stats.last_route == 'ros3'


@pytest.mark.parametrize('splitting', ['lie', 'strang'])
def test_totals_and_read_only_ions_have_the_same_transport_and_budget_as_tracers(splitting):
    control = _column(totals=False, splitting=splitting)
    lab = _column(splitting=splitting)
    for model in (control, lab):
        # Exercise the reaction/transport splitting even though the tracers do not react.
        model.rates['R'] = '0'
        model.solve(verbose=False)
    for name in ('DIC', 'Bg', 'Ca2', 'TH2S', 'O2'):
        assert_array_equal(_history(lab, name), _history(control, name))
        assert_array_equal(lab.inventory(name), control.inventory(name))
        actual, expected = lab.boundary_flux(name), control.boundary_flux(name)
        for field in ('top_flux', 'top_advective', 'bottom_flux', 'bottom_advective'):
            assert_array_equal(getattr(actual, field), getattr(expected, field))
    assert not lab.diagnostics.keys() & (lab.species.keys() | lab.profiles.keys())
    assert lab.HCO3 is lab.diagnostics['HCO3']
    for lookup in (lab.inventory, lab.boundary_flux):
        with pytest.raises(KeyError):
            lookup('HCO3')


def _sulfide_batch(method):
    lab = Batch(1.0, 0.1, ode_method=method, rtol=1e-10, atol=1e-14)
    lab.add_species('TH2S', 1.0)
    lab.add_species('Bg', 0.6)
    lab.add_acid(_SULFIDE, 7.0, total='TH2S')
    lab.add_background_charge('Bg')
    lab.add_water_diagnostics()
    lab.set_acid_base_constants(conc_to_molar=_SCALE)
    lab.constants['k'] = 5.0
    lab.rates['R'] = 'k * HS'
    lab.dcdt['TH2S'] = '-R'
    return lab


@pytest.mark.parametrize('method', ['scipy', 'batched_stiff'])
def test_reactions_use_current_total_and_previous_equilibrium_fraction(method):
    lab = _sulfide_batch(method)
    lab.solve(verbose=False)
    total = _history(lab, 'TH2S')[0]
    fraction = lab.HS.alpha[0, :-1]
    expected = total[:-1] * np.exp(-lab.constants.k * fraction * lab.dt)
    assert_allclose(total[1:], expected, rtol=1e-8, atol=0)


@pytest.mark.parametrize('method,key', [
    ('scipy', 'dydt_vectorized'), ('batched_stiff', 'batched_stiff'),
])
def test_updating_constants_refreshes_live_fractions_without_recompiling(method, key):
    lab = _sulfide_batch(method)
    lab.integrate_one_timestep(1)
    compiled = lab.dynamic_functions[key]
    pH_history = _history(lab, 'pH').copy()
    fraction_history = lab.HS.alpha.copy()
    initial = _history(lab, 'TH2S')[0, 1]
    lab.set_acid_base_constants(pKa={'TH2S': [[8.0]]}, pKw=[12.0])
    assert_array_equal(_history(lab, 'pH'), pH_history)
    assert_array_equal(lab.HS.alpha, fraction_history)
    fraction = mass_action_fractions(lab.profiles.pH.item(), [8.0])[1]
    assert abs(fraction - fraction_history[0, 1]) > 0.1
    lab.integrate_one_timestep(2)
    assert lab.dynamic_functions[key] is compiled
    expected = initial * np.exp(-lab.constants.k * fraction * lab.dt)
    assert_allclose(_history(lab, 'TH2S')[0, 2], expected, rtol=1e-8, atol=0)


@pytest.mark.parametrize('override', [False, True])
def test_background_charge_round_trip_over_temperature_gradient(override):
    lab = _column()
    overrides = {'DIC': 2.5, 'Ca2': 1.0 + lab.x, 'Bg': 500, 'TH2S': 0.5} if override else None
    bg = lab.background_charge_for_ph(7.5, overrides)
    if override:
        for name in ('DIC', 'Ca2', 'TH2S'):
            lab.species[name].concentration[:, 0] = overrides[name]
    lab.Bg.concentration[:, 0] = bg
    lab.integrate_one_timestep(1)
    assert bg.shape == (lab.N,)
    assert_allclose(_history(lab, 'pH')[:, 0], 7.5, rtol=0, atol=1e-10)


@pytest.mark.parametrize('name', ['DIC', 'pH', 'TIME', '_internal', 'k', 'aux', 'R'])
def test_diagnostic_names_cannot_shadow_states_or_expression_names(name):
    lab = Batch(1, 1)
    lab.add_species('DIC', 2)
    lab.constants['k'] = 1
    lab.functions['aux'] = 'k'
    lab.rates['R'] = 'aux'
    with pytest.raises(ValueError):
        lab.add_acid(['CO2', 'HCO3', name], [6.35, 10.33], total='DIC')
    assert not lab.diagnostics


@pytest.mark.parametrize('namespace,name', [
    ('constants', 'HS'), ('functions', 'OH'), ('rates', 'H'), ('constants', '_pml_alpha_HS'),
])
def test_pre_run_rejects_late_expression_collisions(namespace, name):
    lab = _sulfide_batch('scipy')
    getattr(lab, namespace)[name] = 0
    with pytest.raises(ValueError, match='reserved for acid-base diagnostics'):
        lab.solve(verbose=False)


def test_totals_registration_and_background_reaction_validation():
    lab = Batch(1, 1)
    with pytest.raises(ValueError, match='background charge'):
        lab.background_charge_for_ph(7.5)
    with pytest.raises(ValueError, match='registered species'):
        lab.add_acid(_SULFIDE, 7.0, total='TH2S')
    with pytest.raises(ValueError, match='registered species'):
        lab.add_ion('Ca2', 2, read_only=True)
    lab.add_species('TH2S', 1)
    lab.add_acid(_SULFIDE, 7.0, total='TH2S')
    with pytest.raises(ValueError, match='already in an acid-base component'):
        lab.add_acid(('HA', 'A'), 7.0, total='TH2S')
    with pytest.raises(ValueError, match='already registered'):
        lab.add_species('HS', 0)
    lab.add_species('Bg', 0)
    lab.add_background_charge('Bg')
    with pytest.raises(ValueError, match='Only one'):
        lab.add_background_charge('TH2S')
    lab.dcdt['Bg'] = '1'
    with pytest.raises(ValueError, match='zero reaction term'):
        lab.solve(verbose=False)


@pytest.mark.parametrize('henry_first', [False, True])
def test_henry_partition_rejects_diagnostics(henry_first):
    lab = Batch(1, 1)
    lab.add_species('DIC', 2)
    lab.add_species('CO2gas', 0)
    if henry_first:
        lab.add_partition_equilibrium('CO2', 'CO2gas', 0.83)
    lab.add_acid(_CARBONATE, [6.35, 10.33], total='DIC')
    with pytest.raises(ValueError, match='Henry partitioning requires species'):
        if henry_first:
            lab.solve(verbose=False)
        else:
            lab.add_partition_equilibrium('CO2', 'CO2gas', 0.83)


def test_constants_validation_is_atomic_and_copies_per_node_inputs():
    lab = _column()
    pkw, carbonate, _, _ = freshwater_pks(np.linspace(0, 30, lab.N))
    lab.set_acid_base_constants(pKa={'DIC': carbonate}, pKw=pkw)
    with pytest.raises(ValueError, match='one value per node'):
        lab.set_acid_base_constants(pKa={'DIC': carbonate + 1}, pKw=[14])
    with pytest.raises(ValueError, match='ascending order'):
        lab.set_acid_base_constants(pKa={'DIC': carbonate[:, ::-1]})
    with pytest.raises(KeyError, match='unknown'):
        lab.set_acid_base_constants(pKa={'DIC': carbonate + 1, 'unknown': [7.0]})
    with pytest.raises(ValueError, match='conc_to_molar'):
        lab.set_acid_base_constants(pKw=14, conc_to_molar=True)

    copy_pkw, copy_pka = pkw.copy(), carbonate.copy()
    pkw[:] = 0
    carbonate[:] = 0
    lab.solve(verbose=False)
    _check_diagnostics(lab, 'DIC', _CARBONATE, copy_pka)
    assert_allclose(_history(lab, 'H') * _history(lab, 'OH') * _SCALE**2,
                    np.broadcast_to(10.0**(-copy_pkw[:, None]), (lab.N, lab.time.size)),
                    rtol=1e-12, atol=0)


@pytest.mark.parametrize('method', ['scipy', 'batched_stiff', 'rk4', 'butcher5'])
def test_reconstruct_rates_uses_each_stored_fraction_and_water_concentration(method):
    lab = _column(method=method)
    _enable_sulfide_reaction(lab)
    lab.rates['water'] = 'H + OH'
    lab.solve(verbose=False)
    lab.reconstruct_rates()
    expected = lab.constants.k * _history(lab, 'O2') * _history(lab, 'TH2S') * lab.HS.alpha
    assert_allclose(lab.estimated_rates.R, expected, rtol=1e-12, atol=0)
    assert_allclose(lab.estimated_rates.water, _history(lab, 'H') + _history(lab, 'OH'),
                    rtol=1e-12, atol=0)


def _step(lab, first, last):
    for i in range(first, last + 1):
        lab.integrate_one_timestep(i)


def _pickle_copy(lab):
    return pickle.loads(pickle.dumps(lab))


@pytest.mark.parametrize('method', ['scipy', 'scipy_sequential', 'batched_stiff'])
@pytest.mark.parametrize('clone', [copy.deepcopy, _pickle_copy])
def test_mid_run_copies_use_their_own_acid_base_bindings(method, clone):
    original = _sulfide_batch(method)
    _step(original, 1, 5)
    other = clone(original)
    for model, pka in ((original, 6.0), (other, 8.0)):
        model.set_acid_base_constants(pKa={'TH2S': [pka]})
    for model, pka in ((original, 6.0), (other, 8.0)):
        _step(model, 6, 10)
        fresh = _sulfide_batch(method)
        _step(fresh, 1, 5)
        fresh.set_acid_base_constants(pKa={'TH2S': [pka]})
        _step(fresh, 6, 10)
        assert_array_equal(_history(model, 'TH2S'), _history(fresh, 'TH2S'))
    assert not np.array_equal(_history(original, 'TH2S'), _history(other, 'TH2S'))


def test_legacy_species_accept_per_node_constants_and_update_by_first_form():
    lab = Column(1.0, 0.25, 0.1, 0.1)
    for name, amount in (('HA', 1.0), ('A', 0.0)):
        lab.add_species(1, name, 0, amount, 0, 'flux', 0, 'flux', int_transport=False)
    lab.add_acid(('HA', 'A'), 4.0)
    pka = np.linspace(4, 6, lab.N)[:, None]
    lab.set_acid_base_constants(pKa={'HA': pka})
    lab.solve(verbose=False)
    expected = mass_action_fractions(_history(lab, 'pH'), pka[:, None, :])
    assert_allclose(_history(lab, 'HA'), expected[..., 0], rtol=1e-12)
    assert_allclose(_history(lab, 'A'), expected[..., 1], rtol=1e-12)


def test_negative_signed_total_is_only_clipped_for_charge_balance():
    lab = Batch(1.0, 1.0)
    lab.add_species('TH2S', -1.0, allow_negative=True)
    lab.add_acid(_SULFIDE, 7.0, total='TH2S')
    with pytest.warns(RuntimeWarning, match='was treated as zero'):
        lab.solve(verbose=False)
    assert_array_equal(_history(lab, 'pH'), [[7.0, 7.0]])
    assert_array_equal(_history(lab, 'H2S') + _history(lab, 'HS'), _history(lab, 'TH2S'))


def test_water_only_diagnostic_is_available_to_reactions():
    lab = Batch(1.0, 1.0)
    lab.add_species('product', 0)
    lab.add_water_diagnostics(hydrogen=None, hydroxide='hydroxide')
    lab.set_acid_base_constants(pKw=12, conc_to_molar=_SCALE)
    lab.dcdt['product'] = 'hydroxide'
    lab.solve(verbose=False)
    assert set(lab.diagnostics) == {'hydroxide'}
    assert_array_equal(_history(lab, 'pH'), [[6.0, 6.0]])
    assert_allclose(lab.product.concentration[0, 1], 10.0**(-6) / _SCALE, rtol=1e-12)
