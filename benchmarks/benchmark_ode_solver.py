#!/usr/bin/env python
"""
Benchmark script for comparing vectorized vs sequential ODE solvers.

This script measures performance of the vectorized ODE solver against the
sequential (scipy_sequential) solver for various problem sizes.

Usage:
    poetry run python benchmarks/benchmark_ode_solver.py

    # Or with specific configurations:
    poetry run python benchmarks/benchmark_ode_solver.py --quick
    poetry run python benchmarks/benchmark_ode_solver.py --full

    # Stiff cases: Column - Sediment example (N=126, 19 species) and a
    # three-species stiff column for N = 51, 201, 801:
    poetry run python benchmarks/benchmark_ode_solver.py --stiff --steps 3
"""

import argparse
import json
import re
import time
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import List

import numpy as np

# Add parent directory to path for imports
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from porousmedialab.column import Column


@dataclass
class BenchmarkResult:
    """Median timing and solver configuration for a benchmark case."""
    N: int
    num_species: int
    method: str
    time_seconds: float
    timesteps: int
    with_transport: bool
    rtol: float
    atol: float

    @property
    def time_per_step_ms(self) -> float:
        return (self.time_seconds / self.timesteps) * 1000


def _time_solves(build, repetitions):
    """Time fresh solves and retain the last solved column for verification."""
    if repetitions < 1:
        raise ValueError("repetitions must be positive")
    times = []
    for _ in range(repetitions):
        column = build()
        start = time.perf_counter()
        column.solve(verbose=False)
        times.append(time.perf_counter() - start)
    return column, float(np.median(times))


def _concentrations(column):
    return {name: species.concentration for name, species in column.species.items()}


def _assert_equivalent(sequential, vectorized, *, rtol, atol):
    if sequential.keys() != vectorized.keys():
        raise AssertionError("SciPy methods produced different species")
    for name in sequential:
        np.testing.assert_allclose(sequential[name], vectorized[name], rtol=10 * rtol,
                                   atol=10 * atol, err_msg=f"Solvers differ for {name}")


def run_benchmark(
    N: int,
    num_species: int,
    method: str,
    tend: float = 0.5,
    dt: float = 0.01,
    with_transport: bool = False,
    warmup: bool = True,
    repetitions: int = 3,
) -> tuple[BenchmarkResult, dict[str, np.ndarray]]:
    """Benchmark one configuration and retain its full concentration histories.

    Args:
        N: Number of spatial points (actual N will be N+1)
        num_species: Number of chemical species
        method: ODE method ('scipy' for vectorized, 'scipy_sequential' for sequential)
        tend: End time of simulation
        dt: Timestep
        with_transport: If True, enable transport (advection-diffusion)
        warmup: If True, run once before timing to warm up caches
        repetitions: Number of fresh solves to time

    Returns:
        Median timing result and a mapping of species names to concentration histories
    """
    length = N * 0.1  # dx = 0.1

    def create_column():
        col = Column(
            length=length,
            dx=0.1,
            tend=tend,
            dt=dt,
            w=0.1 if with_transport else 0,
            ode_method=method
        )

        # Add species
        for i in range(num_species):
            D = 10.0 / (1 + i) if with_transport else 0
            fixed_inlet = with_transport and i == 0
            init_conc = 0 if fixed_inlet else 1.0

            col.add_species(
                theta=0.9,
                name=f'S{i}',
                D=D,
                init_conc=init_conc,
                bc_top_value=int(fixed_inlet),
                bc_top_type='dirichlet' if fixed_inlet else 'flux',
                bc_bot_value=0,
                bc_bot_type='flux',
                int_transport=with_transport
            )

        # Simple bimolecular reaction: S0 + S1 -> products
        col.constants['k'] = 0.1
        col.rates['R'] = 'k * S0 * S1'
        col.dcdt['S0'] = '-R'
        col.dcdt['S1'] = '-R'

        return col

    if warmup:
        create_column().solve(verbose=False)

    col, elapsed = _time_solves(create_column, repetitions)
    return BenchmarkResult(
        N=col.N,
        num_species=num_species,
        method=method,
        time_seconds=elapsed,
        timesteps=len(col.time) - 1,
        with_transport=with_transport,
        rtol=col.rtol,
        atol=col.atol,
    ), _concentrations(col)


def run_benchmark_suite(
    N_values: List[int],
    species_values: List[int],
    with_transport: bool = False,
    verbose: bool = True,
    repetitions: int = 3,
) -> List[dict]:
    """Run a suite of benchmarks comparing vectorized vs sequential.

    Args:
        N_values: List of spatial point counts to test
        species_values: List of species counts to test
        with_transport: If True, enable transport
        verbose: If True, print results as they complete
        repetitions: Number of timed solves per method

    Returns:
        List of result dictionaries with speedup calculations
    """
    results = []

    if verbose:
        mode = "with transport" if with_transport else "reactions only"
        print(f"\nBenchmark Suite ({mode}):")
        print("-" * 75)
        print(f"{'N':<8} {'Species':<10} {'Sequential':<14} {'Vectorized':<14} {'Speedup':<10}")
        print("-" * 75)

    for N in N_values:
        for num_species in species_values:
            result_seq, seq = run_benchmark(
                N=N,
                num_species=num_species,
                method='scipy_sequential',
                with_transport=with_transport,
                repetitions=repetitions,
            )
            result_vec, vec = run_benchmark(
                N=N,
                num_species=num_species,
                method='scipy',
                with_transport=with_transport,
                repetitions=repetitions,
            )
            _assert_equivalent(seq, vec, rtol=result_vec.rtol, atol=result_vec.atol)

            speedup = result_seq.time_seconds / result_vec.time_seconds

            result = {
                'N': result_seq.N,
                'num_species': num_species,
                'sequential_time': result_seq.time_seconds,
                'vectorized_time': result_vec.time_seconds,
                'speedup': speedup,
                'with_transport': with_transport,
                'timesteps': result_seq.timesteps
            }
            results.append(result)

            if verbose:
                print(
                    f"{result['N']:<8} "
                    f"{num_species:<10} "
                    f"{result_seq.time_seconds:<14.3f}s "
                    f"{result_vec.time_seconds:<14.3f}s "
                    f"{speedup:<10.1f}x"
                )

    return results


def print_summary(results: List[dict]):
    """Print summary statistics from benchmark results."""
    if not results:
        return

    speedups = [r['speedup'] for r in results]

    print("\n" + "=" * 75)
    print("SUMMARY")
    print("=" * 75)
    print(f"  Min speedup:     {min(speedups):.1f}x")
    print(f"  Max speedup:     {max(speedups):.1f}x")
    print(f"  Mean speedup:    {np.mean(speedups):.1f}x")
    print(f"  Median speedup:  {np.median(speedups):.1f}x")

    # Find best case
    best = max(results, key=lambda x: x['speedup'])
    print(f"\n  Best case: N={best['N']}, S={best['num_species']} -> {best['speedup']:.1f}x")

    # Find worst case
    worst = min(results, key=lambda x: x['speedup'])
    print(f"  Worst case: N={worst['N']}, S={worst['num_species']} -> {worst['speedup']:.1f}x")


SEDIMENT_NOTEBOOK = Path(__file__).resolve().parents[1] / 'tests' / 'fixtures' / 'legacy_examples' / 'Column - Sediment.ipynb'


class _CountingColumn(Column):
    """Column that counts evaluations of the vectorized reaction function."""

    rhs_calls = 0

    def _exec_ode_function(self, func_str, func_name):
        function = super()._exec_ode_function(func_str, func_name)

        def counted(t, y):
            self.rhs_calls += 1
            return function(t, y)
        return counted if func_name == 'f_vectorized' else function


def build_sediment_column(steps, method, column_class=Column):
    """Return the Column - Sediment example model for ``steps`` time steps."""
    cells = json.loads(SEDIMENT_NOTEBOOK.read_text(encoding='utf-8'))['cells']
    sources = [''.join(cell['source']) for cell in cells]
    source = next((cell for cell in sources if 'sediment = Column(' in cell), '')
    source, set_tend = re.subn(r'(?m)^t = 1$', f't = {steps} * 1e-3', source)
    source, cut_solve = re.subn(r'(?m)^sediment\.solve\(\)$', '', source)
    if (set_tend, cut_solve) != (1, 1):
        raise RuntimeError('Column - Sediment notebook changed: expected one duration and one solve')
    namespace = {'Column': column_class, 'np': np}
    exec(source, namespace)
    column = namespace['sediment']
    column.ode_method = method
    shape = (column.N, len(column.species), len(column.time))
    if shape != (126, 19, steps + 1):
        raise RuntimeError(f'Column - Sediment notebook changed: {shape}')
    return column


def build_stiff_chain_column(num_points, method, column_class=Column, steps=20):
    """Return a stiff Robertson-type column with three immobile species."""
    column = column_class(length=(num_points - 1) * 0.1, dx=0.1, tend=steps * 0.01,
                          dt=0.01, ode_method=method)
    profiles = (np.linspace(0.5, 1.0, num_points), 0.0, 0.0)
    for name, init_conc in zip('ABC', profiles):
        column.add_species(theta=1, name=name, D=0, init_conc=init_conc,
                           bc_top_value=0, bc_top_type='flux', bc_bot_value=0,
                           bc_bot_type='flux', int_transport=False)
    column.constants.update(k1=0.04, k2=3e7, k3=1e4)
    column.rates.update(r1='k1 * A', r2='k2 * B * B', r3='k3 * B * C')
    column.dcdt.update(A='-r1 + r3', B='r1 - r2 - r3', C='r2')
    return column


def time_stiff_case(label, build, repetitions):
    """Print median solve times and reaction work for the stiff case."""
    vectorized, vectorized_time = _time_solves(lambda: build('scipy', Column), repetitions)
    sequential, sequential_time = _time_solves(lambda: build('scipy_sequential', Column), repetitions)
    batched, batched_time = _time_solves(lambda: build('batched_stiff', Column), repetitions)
    _assert_equivalent(_concentrations(sequential), _concentrations(vectorized),
                       rtol=vectorized.rtol, atol=vectorized.atol)
    _assert_equivalent(_concentrations(batched), _concentrations(vectorized),
                       rtol=batched.rtol, atol=batched.atol)
    print(f"  {label:<24} {'scipy':<17} {vectorized_time:9.4f}s")
    print(f"  {label:<24} {'scipy_sequential':<17} {sequential_time:9.4f}s")
    print(f"  {label:<24} {'batched_stiff':<17} {batched_time:9.4f}s")
    stats = batched.reaction_solver_stats
    print(f"  {label:<24} ROS3 node attempts: {stats.node_attempts}, fallbacks: {stats.fallback_calls}")
    counting = build('scipy', _CountingColumn)
    counting.solve(verbose=False)
    print(f"  {label:<24} vectorized RHS evaluations: {counting.rhs_calls}")


def run_stiff_benchmark(steps, repetitions):
    """Benchmark the stiff sediment example and the N scaling of a stiff column."""
    print(f"\nStiff benchmarks (median of {repetitions}):")
    time_stiff_case(f'Sediment, {steps} steps',
                    lambda method, cls: build_sediment_column(steps, method, cls),
                    repetitions)
    for num_points in (51, 201, 801):
        time_stiff_case(f'stiff chain, N={num_points}',
                        lambda method, cls: build_stiff_chain_column(num_points, method, cls),
                        repetitions)


def main():
    parser = argparse.ArgumentParser(
        description='Benchmark vectorized vs sequential ODE solvers'
    )
    parser.add_argument(
        '--quick',
        action='store_true',
        help='Run quick benchmark with fewer configurations'
    )
    parser.add_argument(
        '--full',
        action='store_true',
        help='Run full benchmark with many configurations'
    )
    parser.add_argument(
        '--transport',
        action='store_true',
        help='Include transport benchmarks'
    )
    parser.add_argument(
        '--stiff',
        action='store_true',
        help='Run the stiff benchmarks only (Column - Sediment and N scaling)'
    )
    parser.add_argument('--steps', type=int, default=3,
                        help='Sediment time steps for --stiff (default: 3)')
    parser.add_argument('--repetitions', type=int, default=3,
                        help='Timed runs per case and solver (default: 3)')
    args = parser.parse_args()
    if args.repetitions < 1:
        parser.error('--repetitions must be positive')
    if args.stiff:
        run_stiff_benchmark(args.steps, args.repetitions)
        return

    print("=" * 75)
    print("PorousMediaLab ODE Solver Benchmark")
    print("=" * 75)
    print(f"  Vectorized solver: ode_method='scipy' (default)")
    print(f"  Sequential solver: ode_method='scipy_sequential'")
    print()

    if args.quick:
        N_values = [50, 100]
        species_values = [2, 3]
    elif args.full:
        N_values = [20, 50, 100, 200, 500]
        species_values = [2, 3, 5, 10]
    else:
        # Default: moderate benchmark
        N_values = [50, 100, 200, 500]
        species_values = [2, 5]

    # Reactions only benchmark
    results_reactions = run_benchmark_suite(
        N_values=N_values,
        species_values=species_values,
        with_transport=False,
        repetitions=args.repetitions,
    )

    # Transport benchmark (optional)
    results_transport = []
    if args.transport:
        results_transport = run_benchmark_suite(
            N_values=N_values[:3],  # Smaller set for transport
            species_values=[2, 3],
            with_transport=True,
            repetitions=args.repetitions,
        )

    # Print summaries
    print("\n" + "=" * 75)
    print("REACTIONS ONLY SUMMARY")
    print_summary(results_reactions)

    if results_transport:
        print("\n" + "=" * 75)
        print("WITH TRANSPORT SUMMARY")
        print_summary(results_transport)

    print("\n" + "=" * 75)
    print("NOTES:")
    print("  - Both solvers use LSODA with the same error tolerances")
    print("  - Speedup is highest for large N and moderate species count")
    print("=" * 75)


if __name__ == '__main__':
    main()
