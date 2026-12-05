"""Regression tests for benchmark workloads."""

from benchmarks.benchmark_batched_reactions import timed_solve
from benchmarks.benchmark_ode_solver import run_benchmark
from benchmarks.benchmark_optimizations import create_test_column


def test_ode_benchmark_supports_a_dozen_transported_species():
    timing, concentrations = run_benchmark(
        N=10, num_species=12, method='scipy', tend=0.01,
        with_transport=True, warmup=False, repetitions=1,
    )

    assert len(concentrations) == 12
    assert concentrations['S11'].shape == (timing.N, timing.timesteps + 1)


def test_optimizations_benchmark_uses_positive_diffusivity_for_every_species():
    column = create_test_column(N=10, num_species=12, tend=0.01)
    assert len(column.species) == 12
    assert all(species.D > 0 for species in column.species.values())


def test_batched_benchmark_counts_the_scipy_reference_rhs():
    model, timing = timed_solve('sediment', 1, 'LSODA')
    assert len(timing['step_ns']) == model.time.size - 1 == 1
    assert timing['work']['rhs_calls'] > 0
    assert timing['work']['rhs_node_evals'] == timing['work']['rhs_calls'] * model.N
