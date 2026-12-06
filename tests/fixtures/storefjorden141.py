"""Storefjorden sediment benchmark with daily forcing, irrigation and rising gas."""
import math

import numpy as np

from porousmedialab.column import Column

L = 30.0
PHI_IN, PHI_F, XB = 0.95, 0.85, 0.5
W_INF, W_CH4G = 0.1, 32.5          # cm/yr
ALFA0, DB = 7.2, 5.0               # 1/yr, cm2/yr
SO4_BOTTOM_FX = 91.213             # umol cm-2 yr-1, inward (upward) bulk diffusive flux (MLS default)
DT = 1.0 / 365
AQUEOUS = ('O2', 'NO3', 'SO4', 'TNH4', 'TH2S', 'CH4aq', 'DIC')
GAS = ('CH4g',)
SOLIDS = ('OM1', 'OM2')
SINKS = ('N2_sink',)
MOBILE = AQUEOUS + GAS + SOLIDS
ALL = MOBILE + SINKS
D_MOL = dict(O2=350.0, NO3=300.0, SO4=170.0, TNH4=310.0, TH2S=280.0, CH4aq=270.0, DIC=190.0, CH4g=270.0)
COMPARE_X = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 7.5, 10.0, 15.0, 20.0,
                      25.0, 30.0])
SWI_GROUPS = {'O2': ('O2',), 'NO3': ('NO3',), 'SO4': ('SO4',), 'TNH4': ('TNH4',), 'DIC': ('DIC',),
              'CH4': ('CH4aq', 'CH4g'), 'TH2S': ('TH2S',)}


def porosity(x):
    return (PHI_IN - PHI_F) * np.exp(-np.asarray(x, float) / XB) + PHI_F


def temperature(day):
    return 5.0 + 3.0 * math.sin(2 * math.pi * (day - 120) / 365)


def constants(day):
    q = 2.0 ** ((temperature(day) - 5.0) / 10.0)
    return dict(k_OM1=1.0 * q, k_OM2=0.02 * q, K_O2=0.02, K_NO3=0.005, K_SO4=0.1, k_nit=100.0 * q,
                k_hs=200.0 * q, k_ch4=1000.0 * q, k_aom=10.0 * q, k_ex=5.0, CH4sat=1.5)


def bath(day):
    hyp = max(0.0, math.sin(2 * math.pi * (day - 180) / 365)) ** 2
    return dict(O2=0.30 - 0.25 * hyp, NO3=0.03 + 0.01 * math.cos(2 * math.pi * day / 365), SO4=0.2,
                TNH4=0.01 + 0.02 * hyp, TH2S=0.0, CH4aq=0.001, DIC=1.0)


def solid_flux(day):
    return dict(OM1=200.0 * (1 + 0.6 * math.sin(2 * math.pi * (day - 150) / 365)), OM2=100.0)


def diffusivities(x, day, gas_D='molecular'):
    phi = porosity(x)
    tau2 = 1.0 - np.log(phi ** 2)
    f = 1.0 + 0.025 * (temperature(day) - 4.0)
    out = {s: D_MOL[s] * f / tau2 + DB for s in AQUEOUS}
    out['CH4g'] = (D_MOL['CH4g'] * f / tau2 + DB) if gas_D == 'molecular' else np.full_like(x, DB)
    out.update({s: np.full_like(x, DB) for s in SOLIDS})
    return out


def initial(x):
    x = np.asarray(x, float)
    return dict(O2=0.3 * np.exp(-x / 0.3), NO3=0.03 * np.exp(-x), SO4=0.2 + 0.8 * x,
                TNH4=0.01 + 0.5 * (1 - np.exp(-x / 3)), TH2S=0.5 * (1 - np.exp(-x / 5)),
                CH4aq=0.001 + 0.5 * (1 - np.exp(-x / 10)), DIC=1.0 + 3.0 * (1 - np.exp(-x / 5)),
                CH4g=0.01 * (1 - np.exp(-x / 5)), OM1=2000.0 * np.exp(-x / 2), OM2=3000.0 * np.exp(-x / 30),
                N2_sink=np.zeros_like(x))


def column_kwargs(backend='numpy'):
    return dict(streaming=True, splitting='lie', time_weight=1.0, advection='auto',
                ode_method='batched_stiff', negative_policy='raise', negative_tol=1e-8, rtol=1e-6,
                atol=1e-10, reaction_backend=backend)


def build(x=None, dx=None, backend='numpy', gas_D='molecular'):
    """Build the Storefjorden sediment case using the daily MLS call pattern."""
    if (x is None) == (dx is None):
        raise ValueError('give exactly one of x, dx')
    col = Column.from_grid(np.asarray(x, float), DT, DT, **column_kwargs(backend)) if x is not None \
        else Column(L, dx, DT, DT, **column_kwargs(backend))
    x = np.asarray(col.x, float)
    phi = porosity(x)
    u = W_INF * PHI_F / phi
    ws = W_INF * (1 - PHI_F) / (1 - phi)
    vg = u - abs(W_CH4G)
    D = diffusivities(x, 0, gas_D)
    c0 = initial(x)
    F = solid_flux(0)
    for s in AQUEOUS:
        col.add_species(phi, s, D=D[s], init_conc=c0[s], bc_top_value=float(c0[s][0]), bc_top_type='constant',
                        bc_bot_value=SO4_BOTTOM_FX if s == 'SO4' else 0.0, bc_bot_type='flux', w=u,
                        phase='aqueous')
    col.add_species(phi, 'CH4g', D=D['CH4g'], init_conc=c0['CH4g'], bc_top_value=0.0, bc_top_type='constant',
                    bc_bot_value=0.0, bc_bot_type='total_flux', w=vg, phase='aqueous')
    for s in SOLIDS:
        col.add_species(1 - phi, s, D=D[s], init_conc=c0[s], bc_top_value=F[s], bc_top_type='total_flux',
                        bc_bot_value=0.0, bc_bot_type='flux', w=ws, phase='solid', density=1.0)
    col.add_species(1, 'N2_sink', init_conc=c0['N2_sink'], mobile=False)
    col.constants.update(constants(0))
    fo2, fno3, fso4 = 'K_O2/(K_O2+O2)', 'K_NO3/(K_NO3+NO3)', 'K_SO4/(K_SO4+SO4)'
    for om in SOLIDS:
        k = f'k_{om}*{om}'
        col.add_reaction(f'{om}_ox', f'{om} + O2 -> DIC + 0.15 TNH4', rate=f'{k}*O2/(K_O2+O2)', per='solid')
        col.add_reaction(f'{om}_dn', f'{om} + 0.8 NO3 -> DIC + 0.15 TNH4 + 0.4 N2_sink',
                         rate=f'{k}*NO3/(K_NO3+NO3)*{fo2}', per='solid')
        col.add_reaction(f'{om}_sr', f'{om} + 0.5 SO4 -> DIC + 0.5 TH2S + 0.15 TNH4',
                         rate=f'{k}*SO4/(K_SO4+SO4)*{fno3}*{fo2}', per='solid')
        col.add_reaction(f'{om}_mg', f'{om} -> 0.5 CH4aq + 0.5 DIC + 0.15 TNH4',
                         rate=f'{k}*{fso4}*{fno3}*{fo2}', per='solid')
    col.add_reaction('nit', 'TNH4 + 2 O2 -> NO3', rate='k_nit*TNH4*O2')
    col.add_reaction('hs_ox', 'TH2S + 2 O2 -> SO4', rate='k_hs*TH2S*O2')
    col.add_reaction('ch4_ox', 'CH4aq + 2 O2 -> DIC', rate='k_ch4*CH4aq*O2')
    col.add_reaction('aom', 'CH4aq + SO4 -> DIC + TH2S', rate='k_aom*CH4aq*SO4')
    col.add_reaction('exsolve', 'CH4aq -> CH4g', rate='k_ex*CH4aq*CH4aq/(CH4sat + CH4aq)')
    alpha = ALFA0 * np.exp(-0.25 * x)
    for s in AQUEOUS:
        col.add_nonlocal_exchange(s, alpha, c0='top')
    col._sf141 = dict(gas_D=gas_D, D=D)
    return col


def begin_day(col, day):
    """MLS begin_day: constants + changed diffusivities, then bath and solid fluxes for the step."""
    col.set_constants(constants(day))
    D = diffusivities(col.x, day, col._sf141['gas_D'])
    for s in MOBILE:
        if not np.array_equal(D[s], col._sf141['D'][s]):
            col.update_diffusion(s, D[s])
    col._sf141['D'] = D
    for s, v in bath(day).items():
        col.set_boundary(s, top=v)
    for s, v in solid_flux(day).items():
        col.set_boundary(s, top=v)


def receipt_residuals(report):
    """MLS `_assert_receipt` metric per species: residual / flux_scale and the 32-ulp floor."""
    worst = 0.0
    worst_inv = 0.0
    ok = True
    for s in ALL:
        start, end = float(report.inventory_start[s]), float(report.inventory_end[s])
        exported = report.top_flux[s] + report.bottom_flux[s] + report.nonlocal_[s]
        sources = sum(float(np.sum(m[s])) for m in (report.reaction_amounts, report.clamp_amounts,
                                                    report.henry_amounts, report.acid_base_amounts))
        res = abs(end - start + exported - sources)
        scale = sum(abs(float(v)) for v in (report.top_flux[s], report.bottom_flux[s], report.nonlocal_[s],
                                             sources))
        floor = 32 * math.ulp(max(abs(start), abs(end)))
        ok &= res <= max(1e-13 * scale, floor)
        if scale > 0:
            worst = max(worst, res / scale)
        worst_inv = max(worst_inv, res / max(abs(start), abs(end), 1e-300))
    return worst, worst_inv, ok


def compare(m, ref):
    """MLS acceptance metrics vs a reference run (contract 'benchmark' section)."""
    rep = {}
    for g in SWI_GROUPS:
        a, r = np.asarray(m[f'swi:{g}']), np.asarray(ref[f'swi:{g}'])
        rep[f'annual:{g}'] = float(abs(a.sum() - r.sum()) / max(abs(r.sum()), 1e-300))
        rep[f'dailyL2:{g}'] = float(np.linalg.norm(a - r) / max(np.linalg.norm(r), 1e-300))
    for s in MOBILE:
        p, r = np.asarray(m[f'profile:{s}']), np.asarray(ref[f'profile:{s}'])
        rep[f'profile:{s}'] = float(np.max(np.abs(p - r)) / (np.ptp(r) or 1.0))
    return rep


def load(path):
    with np.load(path) as d:
        return {k: (d[k] if d[k].ndim else d[k].item()) for k in d.files}
