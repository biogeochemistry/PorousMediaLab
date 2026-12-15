"""Exact discrete conservation ledger and rate_amounts tests for coupling='monolithic'."""

import numpy as np
import pytest

from porousmedialab import (
    Column,
    Fixed,
    Flux,
    NoFlux,
    TotalFlux,
    reaction_backend,
    stretched_grid,
)

_HAS_NUMBA = reaction_backend.available()
_BACKENDS = ['numpy', 'compiled'] if _HAS_NUMBA else ['numpy']


def _assert_step_closure(report, names, *, tol=1e-12):
    for name in names:
        dI = report.inventory_end[name] - report.inventory_start[name]
        rhs = (
            -report.top_flux[name]
            - report.bottom_flux[name]
            - report.nonlocal_[name]
            + report.reaction_amounts[name]
            + report.clamp_amounts[name]
        )
        denom = max(
            abs(report.inventory_start[name]),
            abs(report.inventory_end[name]),
            abs(report.top_flux[name]),
            abs(report.bottom_flux[name]),
            abs(report.nonlocal_[name]),
            abs(report.reaction_amounts[name]),
            abs(report.clamp_amounts[name]),
            1e-12,
        )
        rel = abs(dI - rhs) / denom
        assert rel <= tol, f"species {name}: closure rel={rel:.3e} > {tol}"
        assert report.henry_amounts[name] == 0.0
        assert report.acid_base_amounts[name] == 0.0


@pytest.mark.parametrize('backend', _BACKENDS)
@pytest.mark.parametrize('uniform', [True, False])
def test_ledger_all_boundary_kinds_exchange_phases_and_rates(backend, uniform):
    """Exact closure <= 1e-12 across Dirichlet+repin, Neumann+adv, TotalFlux, irrigation, phases, pH, accumulators."""
    dt = 0.02
    kw = dict(
        streaming=True,
        ode_method='batched_stiff',
        coupling='monolithic',
        ph_coupling='implicit',
        reaction_backend=backend,
        advection='auto',
        porosity=lambda z: 0.9 - 0.1 * z / 2.0,
        rtol=1e-5,
        atol=1e-10,
    )
    if uniform:
        col = Column(length=2.0, dx=0.2, tend=0.2, dt=dt, **kw)
    else:
        col = Column.from_grid(stretched_grid(2.0, 0.05, 0.25, growth=1.15), tend=0.2, dt=dt, **kw)

    # Dirichlet top (with nonlinear reaction at node 0 -> tests M5 & M6!) + Dirichlet bottom
    col.add_species('O2', D=120.0, w=0.5, init_conc=0.1, phase='aqueous',
                    top=Fixed(0.3), bottom=Fixed(0.05))
    # Neumann top with advection + Neumann bottom
    col.add_species('NH4', D=80.0, w=0.8, init_conc=0.4, phase='aqueous',
                    top=Flux(2.0), bottom=Flux(-0.5))
    # TotalFlux (Danckwerts) top + NoFlux bottom (solid phase with density)
    col.add_species('OM', D=5.0, w=0.2, init_conc=3.0, phase='solid', density=2.4,
                    top=TotalFlux(4.0), bottom=NoFlux())
    # Implicit pH total + non-zero background charge tracer with gradient + irrigation
    col.add_species('DIC', D=70.0, w=0.5, init_conc=2.0, phase='aqueous',
                    top=Fixed(2.0), bottom=NoFlux())
    col.add_species('Bg', D=70.0, w=0.5, init_conc=0.3, phase='aqueous',
                    top=Fixed(0.6), bottom=NoFlux())
    # Bottom TotalFlux (Danckwerts) solute
    col.add_species('BTr', D=40.0, w=-0.3, init_conc=0.5, phase='aqueous',
                    top=NoFlux(), bottom=TotalFlux(-1.5))
    # Immobile accumulator
    col.add_species('Prod', theta=1.0, init_conc=0.0, mobile=False)

    # Bioirrigation with c0='top' on O2 and Bg, explicit c0 on NH4
    col.add_nonlocal_exchange('O2', 4.0 * np.exp(-col.x))
    col.add_nonlocal_exchange('NH4', 2.0 * np.exp(-col.x), c0=0.05)
    col.add_nonlocal_exchange('Bg', 1.5 * np.exp(-col.x))

    col.add_acid(['H2CO3', 'HCO3', 'CO3'], pKa=[6.3, 10.3], charge=0, total='DIC')
    col.add_background_charge('Bg')

    col.constants.update(k_om=15.0, km_o2=0.03, k_nit=20.0)
    col.add_reaction('r_om', 'OM + O2 -> DIC + NH4', 'k_om * OM * O2 / (km_o2 + O2)', per='solid')
    col.add_reaction('r_nit', 'NH4 + 2 O2 -> Prod', 'k_nit * NH4 * O2 * HCO3', per='aqueous')

    names = ('O2', 'NH4', 'OM', 'DIC', 'Bg', 'BTr', 'Prod')

    # Step 1 includes Dirichlet repin of O2 (0.1 -> 0.3 top, 0.1 -> 0.05 bottom)
    r1 = col.step(dt)
    _assert_step_closure(r1, names)

    # Step 2 after mid-run set_boundary repin + diffusion/constant updates
    col.set_boundary('O2', top=Fixed(0.2))
    col.update_diffusion('O2', 150.0)
    col.set_constants(k_om=18.0)
    r2 = col.step(dt)
    _assert_step_closure(r2, names)

    # Verify Bg has zero reaction amount and non-vacuous exact transport-only closure
    for rep in (r1, r2):
        assert abs(rep.reaction_amounts['Bg']) <= 1e-15
        assert abs(rep.top_flux['Bg']) > 1e-3
        assert abs(rep.nonlocal_['Bg']) > 1e-4
        assert abs(rep.bottom_flux['BTr']) > 1e-3
        bg_dI = rep.inventory_end['Bg'] - rep.inventory_start['Bg']
        bg_rhs = -rep.top_flux['Bg'] - rep.bottom_flux['Bg'] - rep.nonlocal_['Bg']
        assert abs(bg_dI - bg_rhs) / max(abs(rep.top_flux['Bg']), 1e-12) <= 1e-12

        # Verify rate_amounts stoichiometry consistency: reaction_amounts == nu @ rate_amounts
        r_om = rep.rate_amounts['r_om']
        r_nit = rep.rate_amounts['r_nit']
        expected = {
            'OM': -r_om,
            'O2': -r_om - 2.0 * r_nit,
            'DIC': r_om,
            'NH4': r_om - r_nit,
            'Prod': r_nit,
        }
        for sp, exp_val in expected.items():
            denom = max(abs(rep.reaction_amounts[sp]), abs(exp_val), abs(r_om) + 2.0 * abs(r_nit), 1e-12)
            assert abs(rep.reaction_amounts[sp] - exp_val) / denom <= 1e-12

        # Verify advective fluxes are non-zero where w != 0 and C != 0
        assert rep.top_advective['O2'] < 0.0
        assert rep.bottom_advective['O2'] > 0.0
        assert rep.nonlocal_['O2'] != 0.0
        assert rep.nonlocal_['NH4'] != 0.0

    # Cumulative mass_balance() closes <= 1e-12 for every physical species
    mb = col.mass_balance()
    for name in names:
        assert mb.species[name].relative_residual <= 1e-12


@pytest.mark.parametrize('backend', _BACKENDS)
def test_rate_amounts_weights_default_reaction_per_species_and_dict_rates(backend):
    """Verify rate_amounts weights match Column phase conversion for per=None, per=<species>, and dict rates."""
    dt = 0.02
    col = Column(length=1.0, dx=0.2, tend=0.1, dt=dt, streaming=True,
                 ode_method='batched_stiff', coupling='monolithic',
                 reaction_backend=backend, porosity=0.8, rtol=1e-6, atol=1e-11)
    # Aqueous default reaction (per=None -> common aqueous capacity phi = 0.8)
    col.add_species('A', D=1.0, init_conc=1.0, phase='aqueous', top=Fixed(1.0), bottom=NoFlux())
    col.add_species('B', D=1.0, init_conc=0.0, phase='aqueous', top=NoFlux(), bottom=NoFlux())
    # Mass-basis solid default reaction (per=None -> common solid capacity (1 - phi) * density = 0.5)
    col.add_species('S1', D=0.2, init_conc=2.0, phase='solid', density=2.5, top=NoFlux(), bottom=NoFlux())
    col.add_species('S2', D=0.2, init_conc=0.0, phase='solid', density=2.5, top=NoFlux(), bottom=NoFlux())
    # Cross-phase reaction with explicit per=<species>
    col.add_species('C', D=1.0, init_conc=1.5, phase='aqueous', top=NoFlux(), bottom=NoFlux())
    col.add_species('D', D=0.2, init_conc=0.0, phase='solid', density=2.5, top=NoFlux(), bottom=NoFlux())
    # Unscaled plain dict rate and plain add_rate(..., per=None) on theta=1 immobile accumulators
    col.add_species('U', theta=1.0, init_conc=1.0, mobile=False)
    col.add_species('V', theta=1.0, init_conc=0.0, mobile=False)

    col.constants.update(k1=2.0, k2=1.5, k3=1.2, k4=0.8, k5=0.5)
    col.add_reaction('rxn_aq', 'A -> B', 'k1 * A')
    col.add_reaction('rxn_sol', 'S1 -> S2', 'k2 * S1')
    col.add_reaction('rxn_cross', 'C -> D', 'k3 * C', per='C')
    col.rates['dict_rate'] = 'k4 * U'
    col.dcdt['U'] = '-dict_rate'
    col.add_rate('plain_rate', 'k5', per=None)
    col.dcdt['V'] = 'plain_rate'

    names = ('A', 'B', 'S1', 'S2', 'C', 'D', 'U', 'V')
    rep = col.step(dt)
    _assert_step_closure(rep, names)

    checks = [
        ('A', -rep.rate_amounts['rxn_aq']),
        ('B', rep.rate_amounts['rxn_aq']),
        ('S1', -rep.rate_amounts['rxn_sol']),
        ('S2', rep.rate_amounts['rxn_sol']),
        ('C', -rep.rate_amounts['rxn_cross']),
        ('D', rep.rate_amounts['rxn_cross']),
        ('U', -rep.rate_amounts['dict_rate']),
        ('V', rep.rate_amounts['plain_rate']),
    ]
    for sp, expected in checks:
        got = rep.reaction_amounts[sp]
        assert abs(got) > 1e-4
        assert abs(got - expected) / max(abs(got), abs(expected), 1e-12) <= 1e-12
    assert rep.rate_amounts['plain_rate'] == pytest.approx(0.5 * 1.0 * dt, rel=1e-12)
    mb = col.mass_balance()
    for name in names:
        assert mb.species[name].relative_residual <= 1e-12
