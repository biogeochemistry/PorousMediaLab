"""Shared Issue #141 benchmark: Vansjo-like early-diagenesis sediment column.

Units: depth cm (positive down from the SWI), time yr, concentration mmol/L (= umol/cm3).
Fixed-mode MLS physics (pml-interface-contract 3.1-3.3): phi(x) = (0.95 - 0.85) exp(-x/0.5) + 0.85,
tortuosity^2 = 1 - ln(phi^2), solute velocity u = w_inf*phi_inf/phi, solid velocity
ws = w_inf*(1 - phi_inf)/(1 - phi), bioirrigation alpha = 7.2 exp(-0.25 x) for solutes,
backward Euler transport (time_weight=1.0) with advection='auto'.

Usage (any grid):
    col = Column.from_grid(x, TEND, DT, **column_kwargs())
    configure(col)
    col.solve(verbose=False)
    m = metrics(col)

The uniform baseline is `make_uniform(dx)`. Reference metrics for a chosen spacing are stored by
`python sediment141.py --ref <dx> --out <npz>` and compared with `compare(m, ref)`.
"""
import argparse
import json
import time

import numpy as np

from porousmedialab.boundary import Fixed, NoFlux, TotalFlux
from porousmedialab.column import Column

L = 30.0
PHI_IN, PHI_F, XB = 0.95, 0.85, 0.5
W_INF = 0.1            # cm/yr burial velocity at depth
ALFA0 = 7.2            # 1/yr bioirrigation at the SWI
F_OM = 200.0           # umol cm-2 yr-1 deposition (bulk area)
TEND, DT = 60.0 / 365, 1.0 / 365
COMPARE_X = np.array([0.0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 20.0, 30.0])
SOLUTES = {  # molecular diffusivity cm2/yr (about 4 C), top Dirichlet value mM
    'O2': (368.0, 0.30), 'NO3': (300.0, 0.03), 'SO4': (170.0, 0.20),
    'NH4': (300.0, 0.0), 'H2S': (280.0, 0.0), 'CH4': (270.0, 0.0)}
CONSTANTS = dict(k_OM=1.0, K_O2=0.02, K_NO3=0.005, K_SO4=0.1,
                 k_nit=100.0, k_hs=200.0, k_ch4=1000.0)


def porosity(x):
    return (PHI_IN - PHI_F) * np.exp(-np.asarray(x, dtype=float) / XB) + PHI_F


def bioturbation(x):
    return 5.0 * np.exp(-np.asarray(x, dtype=float) / 3.0) + 0.05


def column_kwargs():
    return dict(porosity=porosity, time_weight=1.0, advection='auto',
                ode_method='batched_stiff', rtol=1e-6, atol=1e-9,
                units=dict(length='cm', time='yr', concentration='mmol/L'))


def configure(col):
    """Add species, reactions and bioirrigation to a Column built with column_kwargs()."""
    x = np.asarray(col.x, dtype=float)
    phi = porosity(x)
    tau2 = 1.0 - np.log(phi ** 2)
    u = W_INF * PHI_F / phi
    ws = W_INF * (1.0 - PHI_F) / (1.0 - phi)
    Db = bioturbation(x)
    col.add_species('OM', D=Db, init_conc=2000.0 * np.exp(-x / 2.0), phase='solid', w=ws,
                    top=TotalFlux(F_OM), bottom=NoFlux())
    for name, (d0, top) in SOLUTES.items():
        col.add_species(name, D=d0 / tau2 + Db, init_conc=top * np.exp(-x), w=u,
                        top=Fixed(top), bottom=NoFlux())
    for name, value in CONSTANTS.items():
        col.constants[name] = value
    fo2 = 'K_O2/(K_O2+O2)'
    fno3 = 'K_NO3/(K_NO3+NO3)'
    fso4 = 'K_SO4/(K_SO4+SO4)'
    col.add_reaction('R1', 'OM + O2 -> 0.15 NH4', rate='k_OM*OM*O2/(K_O2+O2)', per='solid')
    col.add_reaction('R2', 'OM + 0.8 NO3 -> 0.15 NH4',
                     rate=f'k_OM*OM*NO3/(K_NO3+NO3)*{fo2}', per='solid')
    col.add_reaction('R3', 'OM + 0.5 SO4 -> 0.5 H2S + 0.15 NH4',
                     rate=f'k_OM*OM*SO4/(K_SO4+SO4)*{fno3}*{fo2}', per='solid')
    col.add_reaction('R4', 'OM -> 0.5 CH4 + 0.15 NH4',
                     rate=f'k_OM*OM*{fso4}*{fno3}*{fo2}', per='solid')
    col.add_reaction('R5', 'NH4 + 2 O2 -> NO3', rate='k_nit*NH4*O2')
    col.add_reaction('R6', 'H2S + 2 O2 -> SO4', rate='k_hs*H2S*O2')
    col.add_reaction('R7', 'CH4 + 2 O2 -> ', rate='k_ch4*CH4*O2')
    alpha = ALFA0 * np.exp(-0.25 * x)
    for name in SOLUTES:
        col.add_nonlocal_exchange(name, alpha)
    return col


def make_uniform(dx, tend=TEND, dt=DT, **extra):
    kwargs = column_kwargs()
    kwargs.update(extra)
    return configure(Column(L, dx, tend, dt, **kwargs))


def o2_penetration(x, o2, threshold=1e-3):
    below = np.nonzero(o2 < threshold)[0]
    if below.size == 0:
        return float(x[-1])
    k = int(below[0])
    if k == 0:
        return 0.0
    # Linear interpolation of log concentration between the bracketing nodes.
    a, b = np.log(max(o2[k - 1], 1e-300)), np.log(max(o2[k], 1e-300))
    t = (np.log(threshold) - a) / (b - a)
    return float(x[k - 1] + t * (x[k] - x[k - 1]))


def metrics(col):
    """Grid-independent comparison metrics at the final stored time."""
    x = np.asarray(col.x, dtype=float)
    out = {'N': int(x.size), 'x_min_spacing': float(np.min(np.diff(x)))}
    names = ['OM', *SOLUTES]
    for name in names:
        c = col.species[name]['concentration'][:, -1]
        out[f'profile:{name}'] = np.interp(COMPARE_X, x, c)
        flux = col.boundary_flux(name, slice(1, None))
        swi = np.sum(flux.top_flux) + (np.sum(col.nonlocal_exchange(name, slice(1, None)))
                                       if name in SOLUTES else 0.0)
        out[f'swi_amount:{name}'] = float(swi)                       # outward, over the run
        out[f'swi_last_day:{name}'] = float(col.boundary_flux(name, -1).top_flux
                                            + (col.nonlocal_exchange(name, -1) if name in SOLUTES else 0.0))
        out[f'inventory:{name}'] = float(col.inventory(name, -1))
    out['o2_penetration'] = o2_penetration(x, col.species['O2']['concentration'][:, -1])
    balance = col.mass_balance()
    out['mass_balance_max_rel'] = float(max(np.max(balance[name].relative_residual) for name in names))
    return out


def compare(m, ref):
    """Relative differences against a reference metrics dict (profiles: max abs / range)."""
    report = {}
    for key, value in ref.items():
        if key.startswith('profile:'):
            got = np.asarray(m[key])
            span = float(np.ptp(value)) or 1.0
            report[key] = float(np.max(np.abs(got - value)) / span)
        elif key.startswith(('swi_amount:', 'swi_last_day:', 'inventory:')) or key == 'o2_penetration':
            report[key] = float(abs(m[key] - value) / max(abs(value), 1e-300))
    return report


def _save(path, m):
    np.savez(path, **{k: np.asarray(v) for k, v in m.items()})


def load(path):
    with np.load(path) as data:
        return {k: (data[k] if data[k].ndim else data[k].item()) for k in data.files}


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--ref', type=float, required=True, help='uniform dx')
    parser.add_argument('--out', required=True)
    parser.add_argument('--tend', type=float, default=TEND)
    args = parser.parse_args()
    start = time.perf_counter()
    col = make_uniform(args.ref, tend=args.tend)
    col.solve(verbose=False)
    elapsed = time.perf_counter() - start
    m = metrics(col)
    _save(args.out, m)
    import porousmedialab
    print(json.dumps({'dx': args.ref, 'N': m['N'], 'seconds': round(elapsed, 2),
                      'o2_penetration': m['o2_penetration'], 'pml': porousmedialab.__file__,
                      'swi_O2': m['swi_amount:O2']}))
