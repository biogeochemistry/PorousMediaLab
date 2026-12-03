"""Vansjo-scale stiff stress case for PML #104 (N=301, S=36, k_ch4_o2=1e7, pH enabled).

Frozen reaction table: vansjo_stress_model.json (71 MLS Slice-4 sediment reactions,
`where()` switches, `**`, per-node pK arrays). Performance/accuracy stress fixture,
not a calibrated model. Usage (from a PML checkout):

    PYTHONPATH=<checkout> python -c "import sys; sys.path.insert(0, '<this dir>'); \
        import vansjo_stress as v; c = v.build(steps=3, ode_method='scipy'); c.solve(verbose=False)"

`build(steps, ode_method='scipy', column_class=None, **column_kwargs)` returns an unsolved
Column with dt = 1 day (1/365 yr), tend = steps * dt.
"""
import json
import pathlib

import numpy as np

_HERE = pathlib.Path(__file__).resolve().parent
MODEL = json.loads((_HERE / 'vansjo_stress_model.json').read_text())
L, DX, PHI, DB, W, W_RISE = 30.0, 0.1, 0.92, 5.0, 0.1, 32.5
DT = 1.0 / 365.0


def _profiles(x):
    e = np.exp
    aq = {
        'O2': 0.3 * e(-x / 0.3), 'NO3': 0.05 * e(-x / 1.0) + 1e-5,
        'SO4': 0.15 * e(-x / 10.0) + 0.01, 'TNH4': 0.05 + 0.5 * (1 - e(-x / 5.0)),
        'Fe2': 0.001 + 0.1 * (1 - e(-x / 3.0)), 'TH2S': 1e-4 + 0.05 * (1 - e(-x / 10.0)),
        'PO4': 0.002 + 0.05 * (1 - e(-x / 5.0)), 'Ca2': 0.3 + 0 * x,
        'DIC': 1.0 + 3.0 * (1 - e(-x / 10.0)), 'DOP': 0.005 + 0 * x, 'DOC': 0.1 + 0 * x,
        'CH4aq': 1e-4 + 1.0 * (1 - e(-x / 15.0)),
    }
    solids = {
        'Chl': 0.5 * e(-x / 2.0) + 1e-3, 'POP': 5 * e(-x / 5.0) + 1, 'POC': 100 * e(-x / 5.0) + 20,
        'FeOH3': 50 * e(-x / 5.0) + 5, 'FeOOH': 20 + 0 * x, 'PO4adsa': 1 + 0 * x,
        'PO4adsb': 0.5 + 0 * x, 'PO4adsc': 0.1 + 0 * x, 'AlOH3': 10 + 0 * x,
        'FeS': 1 + 5 * (1 - e(-x / 5.0)), 'FeS2': 1 + 0 * x, 'S0': 0.1 + 0 * x,
        'S8': 0.1 + 0 * x, 'OMS': 0.1 + 0 * x, 'CaCO3': 1 + 0 * x, 'FeCO3': 0.5 + 0 * x,
        'Fe3PO42': 0.05 + 0 * x, 'Ca3PO42': 0.05 + 0 * x,
    }
    return aq, solids


_PKA_DIC = (6.35, 10.33)
_SOLID_FLUX = {'POC': 50.0, 'POP': 5.0, 'Chl': 2.0, 'FeOH3': 20.0, 'AlOH3': 2.0, 'CaCO3': 1.0}


def _bg(aq, pH=7.5):
    h = 10.0 ** -pH
    k1, k2 = 10.0 ** -_PKA_DIC[0], 10.0 ** -_PKA_DIC[1]
    den = h * h + k1 * h + k1 * k2
    a1, a2 = k1 * h / den, k1 * k2 / den
    charge = (2 * aq['Ca2'] + 2 * aq['Fe2'] + aq['TNH4'] - aq['NO3'] - 2 * aq['SO4']
              - aq['DIC'] * (a1 + 2 * a2) + h - 1e-14 / h)
    return -charge


def _pk_arrays(x):
    T = 273.15 + 4.85 + 0.02 * x
    lg = np.log10
    return {
        'pK1_DIC': -(-356.3094 - 0.06091964 * T + 21834.37 / T + 126.8339 * lg(T) - 1684915 / T ** 2),
        'pK2_DIC': -(-107.8871 - 0.03252849 * T + 5151.79 / T + 38.92561 * lg(T) - 563713.9 / T ** 2),
        'pK1_H2S': -(225.838 - 13275.3 / T - 34.6435 * np.log(T)) / np.log(10),
        'pK1_PO4': np.full_like(x, 2.15), 'pK2_PO4': np.full_like(x, 7.20),
        'pK3_PO4': np.full_like(x, 12.35),
    }


def build(steps, ode_method='scipy', column_class=None, **column_kwargs):
    if column_class is None:
        from porousmedialab.column import Column as column_class
    c = column_class(length=L, dx=DX, tend=steps * DT, dt=DT, w=W, ode_method=ode_method,
                     **column_kwargs)
    x = c.x
    aq, solids = _profiles(x)
    aq['Bg'] = _bg(aq)
    D = MODEL['D_mol']
    for name in MODEL['aqueous']:
        c.add_species(theta=PHI, name=name, D=(D[name] if name in D else D['Ca2']) / (1 - np.log(PHI ** 2)) + DB,
                      init_conc=aq[name], bc_top_value=float(aq[name][0]), bc_top_type='constant',
                      bc_bot_value=(0.1 if name == 'SO4' else 0.0), bc_bot_type='flux',
                      allow_negative=(name == 'Bg'))
    for name, Dm in (('HCO3', D['HCO3']), ('CO3', D['CO3'])):
        c.add_species(theta=PHI, name=name, D=Dm / (1 - np.log(PHI ** 2)) + DB, init_conc=0.0,
                      bc_top_value=0.0, bc_top_type='constant', bc_bot_value=0.0, bc_bot_type='flux')
    c.add_species(theta=PHI, name='CH4g', D=D['CH4g'] / (1 - np.log(PHI ** 2)) + DB, init_conc=0.0,
                  bc_top_value=0.0, bc_top_type='constant', bc_bot_value=0.0,
                  bc_bot_type='total_flux', w=W - W_RISE)
    for name in MODEL['solids']:
        c.add_species(theta=1 - PHI, name=name, D=DB, init_conc=solids[name],
                      bc_top_value=_SOLID_FLUX.get(name, 0.0), bc_top_type='total_flux',
                      bc_bot_value=0.0, bc_bot_type='flux')
    c.add_species(theta=1.0, name='N2_sink', D=0.0, init_conc=0.0, bc_top_value=0.0,
                  bc_top_type='flux', bc_bot_value=0.0, bc_bot_type='flux', int_transport=False)
    c.add_acid(['DIC', 'HCO3', 'CO3'], list(_PKA_DIC))
    for ion, z in (('Ca2', 2), ('Fe2', 2), ('TNH4', 1), ('NO3', -1), ('SO4', -2), ('Bg', 1)):
        c.add_ion(ion, z)
    c.constants.update(MODEL['constants'])
    c.constants.update(_pk_arrays(x))
    c.functions['Hplus'] = '10**(-pH)'
    c.rates.update(MODEL['rates'])
    c.dcdt.update(MODEL['dcdt'])
    return c
