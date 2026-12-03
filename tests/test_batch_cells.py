"""Independent reaction cells, result shapes, and single-cell compatibility."""
import pickle

import matplotlib.pyplot as plt
import numpy as np
from numpy.testing import assert_array_equal
import pytest
from scipy import sparse
from scipy.sparse.linalg import SuperLU

from porousmedialab.batch import Batch
from porousmedialab.calibrator import Calibrator
from porousmedialab.lab import NumericalInstabilityError
from porousmedialab.saver import load_dict_from_hdf5


METHODS = ('scipy', 'scipy_sequential', 'rk4', 'butcher5', 'batched_stiff')


def reactive_batch(method, N, initial, constants):
    batch = Batch(1.0, 0.02, method, N=N, rtol=1e-9, atol=1e-13)
    for name, value in initial.items():
        batch.add_species(name, value)
    batch.constants.update(constants)
    batch.rates.update(R1='k*theta**(T-20)*DOC*O2/(Km+O2)', R2='kn*NH4*O2*DayFrac')
    batch.dcdt.update(O2='-R1 - 2*R2', DOC='-R1', CO2='R1', NH4='-R2', NO3='R2')
    batch.add_acid(['CO2', 'HCO3', 'CO3'], [6.35, 10.33])
    batch.add_ion('Na', 1)
    batch.add_ion('NO3', -1)
    batch.add_partition_equilibrium('CH4', 'CH4g', 0.03, gas_water_ratio=0.1)
    return batch


def reaction_inputs(N):
    rng = np.random.default_rng(109)
    limits = dict(O2=(0.05, 0.3), DOC=(0.5, 2.0), CO2=(0.5, 1.5),
                  HCO3=(0.5, 2.0), CO3=(0.0, 0.01), NH4=(0.01, 0.1),
                  NO3=(0.0, 0.05), Na=(1.0, 2.0), CH4=(0.0, 0.1))
    initial = {name: rng.uniform(lo, hi, N) for name, (lo, hi) in limits.items()}
    initial['CH4g'] = np.zeros(N)
    constants = dict(k=rng.uniform(1, 5, N), T=rng.uniform(2, 25, N),
                     theta=1.07, Km=0.02, kn=10.0, DayFrac=0.6)
    return initial, constants


def cell(values, idx):
    return {name: float(value[idx]) if isinstance(value, np.ndarray) else value
            for name, value in values.items()}


def assert_trajectories_equal(actual, expected):
    assert actual.species.keys() == expected.species.keys()
    for name, species in actual.species.items():
        assert_array_equal(species.concentration, expected.species[name].concentration,
                           err_msg=name)


def assert_relative_error(actual, expected, tolerance):
    scale = np.max(np.abs(expected))
    assert np.max(np.abs(actual - expected)) <= tolerance * scale


def test_batch_cells_are_keyword_only():
    batch = Batch(1.0, 0.1, 'rk4')
    assert batch.N == 1
    assert batch.ode_method == 'rk4'
    assert type(Batch(1.0, 0.1, N=np.int64(4)).N) is int
    assert Batch(1.0, 0.1, N=4).N == 4
    with pytest.raises(TypeError):
        Batch(1.0, 0.1, 'scipy', 3)


@pytest.mark.parametrize('N', [True, False, np.bool_(True), 0, -1, 2.0, np.float64(2),
                              '2', None, np.timedelta64(2, 'D')])
def test_invalid_cell_count(N):
    with pytest.raises(ValueError, match='N must be a positive integer'):
        Batch(1.0, 0.1, N=N)


def test_multicell_initial_profiles():
    batch = Batch(0.1, 0.1, N=3)
    batch.add_species('Temperature', -2.0)
    batch.add_species('X', [1, 2, 3])
    batch.solve(verbose=False)
    assert_array_equal(batch.Temperature.concentration, np.full((3, 2), -2.0))
    assert_array_equal(batch.X.concentration[:, 0], [1, 2, 3])


@pytest.mark.parametrize('initial', [[1], [1, 2, 3, 4], [[1], [2], [3]], '1', True, 1j])
def test_multicell_rejects_bad_initial_profiles(initial):
    batch = Batch(1.0, 0.1, N=3)
    with pytest.raises(ValueError, match=r"'X'.*N=3.*shape"):
        batch.add_species('X', initial)
    assert 'X' not in batch.species


@pytest.mark.parametrize('method', METHODS)
def test_nonfinite_initial_concentration_fails_at_run_time(method):
    batch = Batch(0.1, 0.1, method, N=3)
    batch.add_species('X', [1, np.nan, 3])
    with pytest.raises(NumericalInstabilityError, match=r"'X'.*non-finite"):
        batch.solve(verbose=False)


@pytest.mark.parametrize('initial, expected', [
    (5.0, 5.0), (np.float32(5.0), 5.0), (np.array(5.0), 5.0),
    (np.array([5.0]), 5.0), ([5.0], 5.0), (np.array([[5.0]]), 5.0),
    (True, 1.0), ('5', 5.0),
])
def test_single_cell_keeps_legacy_initial_values(initial, expected):
    batch = Batch(1.0, 0.1)
    batch.add_species('X', initial)
    assert batch.X.init_conc is initial
    assert_array_equal(batch.X.concentration[:, 0], [expected])


@pytest.mark.parametrize('method', METHODS)
def test_multicell_shapes_and_no_transport(method, monkeypatch):
    batch = reactive_batch(method, 5, *reaction_inputs(5))
    batch.rates['clock'] = 'TIME'
    shape = (5, batch.time.size)
    assert batch.DOC.concentration.shape == shape
    assert batch.DOC.alpha.shape == batch.DOC.rates.shape == shape
    assert batch.profiles['DOC'].shape == (5,)
    monkeypatch.setattr(batch, 'transport_integrate', lambda i: pytest.fail('Batch used transport'))
    batch.integrate_one_timestep(1)
    assert batch.TIME.concentration.shape == shape
    batch.solve(verbose=False)
    assert not hasattr(batch, 'x')
    assert not any(sparse.issparse(v) or isinstance(v, SuperLU) for v in vars(batch).values())
    for sp in batch.species.values():
        assert sp.concentration.shape == sp.alpha.shape == sp.rates.shape == shape
        assert sp.int_transport is False
        assert not {'AL', 'AR', 'AL_lu'} & sp.keys()
        assert not any(sparse.issparse(v) or isinstance(v, SuperLU) for v in sp.values())
    assert all(v.shape == (5,) for v in batch.profiles.values())
    assert all(rate.shape == shape for rate in batch.estimated_rates.values())

    batch.reconstruct_rates()
    assert all(sp.rates.shape == (5, batch.time.size - 1) for sp in batch.species.values())
    assert all(rate.shape == shape for rate in batch.estimated_rates.values())
    assert_array_equal(batch.estimated_rates['clock'], np.broadcast_to(batch.time, shape))


@pytest.mark.parametrize('method', METHODS)
@pytest.mark.parametrize('vary_constants', [False, True])
def test_six_cells_match_independent_runs(method, vary_constants):
    initial, constants = reaction_inputs(6)
    if not vary_constants:
        constants.update(k=2.0, T=20.0)
    multi = reactive_batch(method, 6, initial, constants)
    multi.solve(verbose=False)
    multi.reconstruct_rates()
    tolerance = 1e-7 if method == 'scipy' else 1e-13
    for i in range(6):
        single = reactive_batch(method, 1, cell(initial, i), cell(constants, i))
        single.solve(verbose=False)
        single.reconstruct_rates()
        for name, species in multi.species.items():
            actual, expected = species.concentration[i], single.species[name].concentration[0]
            if method == 'scipy_sequential':
                assert_array_equal(actual, expected, err_msg=name)
            else:
                assert_relative_error(actual, expected, tolerance)
        for name, rates in multi.estimated_rates.items():
            if method == 'scipy_sequential':
                assert_array_equal(rates[i], single.estimated_rates[name][0], err_msg=name)
            else:
                assert_relative_error(rates[i], single.estimated_rates[name][0], tolerance)
    if method == 'batched_stiff':
        assert multi.reaction_solver_stats.fallback_calls == 0
        assert multi.reaction_solver_stats.last_route == 'ros3'


@pytest.mark.parametrize('N, kwargs', [(1, {}), (3, {'idx': 2})])
def test_batch_plots_select_the_requested_cell(N, kwargs):
    batch = reactive_batch('rk4', N, *reaction_inputs(N))
    batch.solve(verbose=False)
    batch.reconstruct_rates()
    idx = kwargs.get('idx', 0)
    with plt.rc_context({'backend': 'Agg'}):
        try:
            batch.plot_rates(**kwargs)
            for name in sorted(batch.estimated_rates, reverse=True):
                ax = plt.gca()
                assert_array_equal(ax.lines[0].get_ydata(), batch.estimated_rates[name][idx])
                plt.close(ax.figure)

            batch.plot_deltas(**kwargs)
            for name in sorted(batch.species, reverse=True):
                ax = plt.gca()
                assert_array_equal(ax.lines[0].get_ydata(), batch.species[name].rates[idx])
                plt.close(ax.figure)

            batch.plot_fractions(**kwargs)
            for line in plt.gca().lines:
                assert_array_equal(line.get_ydata(), batch.species[line.get_label()].alpha[idx])
        finally:
            plt.close('all')


def test_calibrator_uses_cell_indices():
    batch = Batch(0.1, 0.1, N=3)
    batch.add_species('X', [1, 2, 3])
    batch.solve(verbose=False)
    cal = Calibrator(batch)
    cal.add_measurement('X', [3, 3], batch.time, depth=np.int64(2))
    cal.estimate_error(metric_fun=lambda actual, expected: np.sum((actual - expected)**2),
                       disp=False)
    assert cal.error == 0.0
    for invalid in (3, -1, 1.5, True, np.bool_(True)):
        with pytest.raises(ValueError, match='cell index'):
            cal._depth_index(invalid)
    assert Calibrator(Batch(0.1, 0.1))._depth_index('any') == 0


@pytest.mark.parametrize('method', METHODS)
def test_pickle_multicell_before_solve(method):
    batch = reactive_batch(method, 3, *reaction_inputs(3))
    batch.set_constants(T=[10, 15, 20])
    restored = pickle.loads(pickle.dumps(batch))
    assert restored.constants['T'] is restored._constant_arrays['T']
    for model in (batch, restored):
        model.solve(verbose=False)
    assert_trajectories_equal(restored, batch)


def test_pickle_rk4_after_solve_and_models_without_new_attributes():
    batch = reactive_batch('rk4', 3, *reaction_inputs(3))
    batch.solve(verbose=False)
    batch.__dict__.pop('_constants_changed_in_run')
    restored = pickle.loads(pickle.dumps(batch))
    assert_trajectories_equal(restored, batch)
    restored.reconstruct_rates()
    restored.set_constants(T=[10, 15, 20])
    assert restored.constants['T'] is restored._constant_arrays['T']


def test_hdf5_round_trip_keeps_every_cell(tmp_path):
    batch = reactive_batch('scipy', 3, *reaction_inputs(3))
    batch.solve(verbose=False)
    destination = tmp_path / 'batch.h5'
    batch.save_results_in_hdf5(destination)
    saved = load_dict_from_hdf5(destination)
    assert_array_equal(saved['time'], batch.time)
    for name, species in batch.species.items():
        assert saved['concentrations'][name].shape == (3, batch.time.size)
        assert_array_equal(saved['concentrations'][name], species.concentration)
    for name, rate in batch.estimated_rates.items():
        assert_array_equal(saved['estimated_rates'][name], rate)
