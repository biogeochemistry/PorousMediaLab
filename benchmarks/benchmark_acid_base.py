"""Time the pH solve and total simulation for acid-base models.

Usage:
    poetry run python benchmarks/benchmark_acid_base.py --repeat 5
    poetry run python benchmarks/benchmark_acid_base.py --quick

Run the same script in both checkouts to compare solver revisions. Timings
are medians of fresh simulations, with model construction outside solve().
"""

import argparse
import sys
import time
from pathlib import Path
from statistics import median

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from porousmedialab.batch import Batch
from porousmedialab.column import Column


def calcite_gypsum_column(nodes, steps):
    """Build the calcite-gypsum precipitation example at the given resolution."""
    length, dt, porosity = 10, 0.0025, 0.99
    col = Column(length, length / (nodes - 1), steps * dt, dt, w=5)
    initial = 1e-7 / porosity / 3
    bottom_flux = dict(bc_bot_value=0, bc_bot_type='flux')
    for species, pkas, inlet in [
        (['H2CO3', 'HCO3', 'CO3'], [3.6, 10.32], {'HCO3': 1e-3}),
        (['H2SO4', 'HSO4', 'SO4'], [-10, 1.99], {'SO4': 1e-6}),
    ]:
        for name in species:
            col.add_species(theta=porosity, name=name, D=50, init_conc=initial,
                            bc_top_value=inlet.get(name, 0),
                            bc_top_type='dirichlet' if name in inlet else 'flux',
                            **bottom_flux)
        col.add_acid(species=species, pKa=pkas)

    col.add_species(theta=porosity, name='Ca', D=50, init_conc=1e-9,
                    bc_top_value=1e-2, bc_top_type='dirichlet', **bottom_flux)
    col.add_ion(name='Ca', charge=2)
    for mineral in ('CaCO3', 'CaSO4'):
        col.add_species(theta=1 - porosity, name=mineral, D=5, init_conc=0.0,
                        bc_top_value=0.0, bc_top_type='flux', w=0.0, **bottom_flux)

    col.constants.update(Ks_CaCO3=3.3e-9, Ks_CaSO4=10**-4.58,
                         k_pre=1e-4, k_dis=1e-3, CF=(1 - porosity) / porosity)
    for ion, mineral in [('CO3', 'CaCO3'), ('SO4', 'CaSO4')]:
        col.rates[f'R_pre_{mineral}'] = f'k_pre * (Ca*{ion}/Ks_{mineral}-1)'
        col.rates[f'R_dis_{mineral}'] = f'k_dis * {mineral} * (1 - Ca*{ion}/Ks_{mineral})'
        col.dcdt[mineral] = f'R_pre_{mineral}/CF - R_dis_{mineral}'
        col.dcdt[ion] = f'-R_pre_{mineral} + R_dis_{mineral}*CF'
    col.dcdt['Ca'] = '-R_pre_CaCO3 + R_dis_CaCO3*CF - R_pre_CaSO4 + R_dis_CaSO4*CF'
    return col


def phosphate_titration(steps):
    """Build the phosphate/NaOH batch titration example."""
    batch = Batch(tend=steps * 0.1, dt=0.1)
    phosphate = ['H3PO4', 'H2PO4', 'HPO4', 'PO4']
    for name in phosphate:
        batch.add_species(name=name, init_conc=0.1 / 4)
    batch.add_acid(species=phosphate, pKa=[2.148, 7.198, 12.375])
    for name in ('Na', 'NaOH'):
        batch.add_species(name=name, init_conc=0)
    batch.add_acid(species=['Na', 'NaOH'], charge=1, pKa=[13.8])
    batch.dcdt['NaOH'] = '1e-2'
    return batch


def time_solve(model):
    ph_seconds = 0.0
    solve_ph = model.acid_base_solve_ph

    def timed_ph(i):
        nonlocal ph_seconds
        start = time.perf_counter()
        solve_ph(i)
        ph_seconds += time.perf_counter() - start

    model.acid_base_solve_ph = timed_ph
    try:
        start = time.perf_counter()
        model.solve(verbose=False)
        return ph_seconds, time.perf_counter() - start
    finally:
        del model.acid_base_solve_ph


def report(label, build_model, repeat):
    samples = [time_solve(build_model()) for _ in range(repeat)]
    ph_seconds, total_seconds = map(median, zip(*samples))
    share = median(ph / total for ph, total in samples)
    print(f'{label}: acid-base {ph_seconds * 1000:.3f} ms, '
          f'solve {total_seconds * 1000:.3f} ms, share {share:.1%}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--quick', action='store_true', help='Use smaller, shorter simulations.')
    parser.add_argument('--repeat', type=int, default=3, help='Number of samples for each model.')
    args = parser.parse_args()
    if args.repeat < 1:
        parser.error('--repeat must be positive')

    column_steps, batch_steps = (10, 30) if args.quick else (50, 300)
    print(f'Median of {args.repeat} run(s) per model')
    for nodes in ((51,) if args.quick else (51, 201, 501)):
        report(f'Calcite-gypsum N={nodes} ({column_steps} steps)',
               lambda: calcite_gypsum_column(nodes, column_steps), args.repeat)
    report(f'Phosphate titration N=1 ({batch_steps} steps)',
           lambda: phosphate_titration(batch_steps), args.repeat)


if __name__ == '__main__':
    main()
