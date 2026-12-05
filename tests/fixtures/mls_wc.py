"""Five recorded days from the Storefjorden water-column chemistry replay.

The fixture captures the Batch setup and live inputs of the MLS
water-column year test at MLS ae1f278 and PML 6f0e39e (ROS3 NumPy).
"""

import json
from pathlib import Path

import numpy as np

from porousmedialab import Batch


_HERE = Path(__file__).parent


def build(**options):
    config = json.loads((_HERE / 'mls_wc_config.json').read_text())
    model = Batch(1, 1 / 365, 'batched_stiff', N=config['nz'], streaming=True,
                  negative_policy='raise', rtol=config['rtol'], atol=config['atol'],
                  negative_tol=config['negative_tol'], **options)
    for name in (*config['species'], *config['sinks']):
        model.add_species(name, 0.0, negative_policy='allow' if name == 'Bg' else None)
    model.constants.update({k: np.array(v) if isinstance(v, list) else v
                            for k, v in config['constants'].items()})
    model.rates.update(config['rates'])
    model.dcdt.update(config['dcdt'])
    model.functions.update(config['functions'])
    for total, names, pka, charge in config['acids']:
        model.add_acid(names, np.array(pka), charge=charge, total=total)
    for name, charge in config['ions']:
        model.add_ion(name, charge, read_only=True)
    model.add_background_charge('Bg')
    model.add_water_diagnostics()
    model.set_acid_base_constants(pKw=np.array(config['pKw']), conc_to_molar=config['conc_to_molar'])
    return model


def replay(model, days=5):
    with np.load(_HERE / 'mls_wc_days.npz') as data:
        for i in range(days):
            prefix = f'd{i}_'
            fields = {key[len(prefix):]: data[key] for key in data.files if key.startswith(prefix)}
            values = {k[2:]: v for k, v in fields.items() if k.startswith('c_')}
            pka = {k[4:]: v for k, v in fields.items() if k.startswith('pka_')}
            model.set_constants(values, pKa=pka, pKw=fields['pKw'])
            model.set_state({k[2:]: v for k, v in fields.items() if k.startswith('s_')})
            report = model.step(float(fields['dt']))
            yield model.state, model.profiles['pH'].copy(), report
