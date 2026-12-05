"""Paired timings for ROS3 and the point-major SciPy reaction solvers.

Run from the checkout with:
    poetry run python benchmarks/benchmark_batched_reactions.py --case all --pairs 10
    poetry run python benchmarks/benchmark_batched_reactions.py --case year
"""

import argparse
from contextlib import redirect_stdout
from dataclasses import asdict
import io
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter_ns
from types import FunctionType


THREADS = (
    'OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS',
    'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS',
)
if __name__ == '__main__':
    os.environ.update(dict.fromkeys(THREADS, '1'))

import numpy as np
import scipy

if __package__ in ('', None):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from benchmarks.benchmark_ode_solver import build_sediment_column
from benchmarks.fixtures import vansjo_stress
from porousmedialab.column import Column


CASES = {'sediment': (10, 5), 'vansjo': (3, 10)}
ROS3 = 'batched_stiff'


def build_case(case, steps, method, column_class=Column):
    ode_method = ROS3 if method == ROS3 else 'scipy'
    if case == 'sediment':
        column = build_sediment_column(steps, ode_method, column_class)
    else:
        column = vansjo_stress.build(steps, ode_method, column_class=column_class)
    if method != ROS3:
        column.scipy_method = method
    return column


def accuracy_metrics(column, reference):
    concentrations = np.array([sp['concentration'] for sp in column.species.values()])
    target = np.array([reference.species[name]['concentration'] for name in column.species])
    error = np.abs(concentrations - target) / (1e-6 + 1e-3 * np.abs(target))
    ph = (float(np.max(np.abs(column.pH.concentration - reference.pH.concentration)))
          if 'pH' in column.species else None)
    return {'max': float(error.max()), 'rms': float(np.sqrt(np.mean(error**2))), 'pH': ph}


def passes_accuracy(case, metrics):
    _, max_error = CASES[case]
    return (metrics['max'] <= max_error and metrics['rms'] <= 0.20
            and (case != 'vansjo' or metrics['pH'] <= 1e-3))


class _TimedColumn(Column):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.reaction_ns = []
        self.step_ns = []
        self.rhs_calls = 0

    def _exec_ode_function(self, func_str, func_name, **kwargs):
        function = super()._exec_ode_function(func_str, func_name, **kwargs)
        if func_name != 'f_vectorized':
            return function

        def counted(t, y):
            self.rhs_calls += 1
            return function(t, y)
        # The SciPy reaction stage refreshes live constants through these globals.
        return FunctionType(counted.__code__, function.__globals__, closure=counted.__closure__)

    def _integrate_reactions(self, i):
        start = perf_counter_ns()
        super()._integrate_reactions(i)
        self.reaction_ns.append(perf_counter_ns() - start)

    def integrate_one_timestep(self, i):
        start = perf_counter_ns()
        super().integrate_one_timestep(i)
        self.step_ns.append(perf_counter_ns() - start)


def timed_solve(case, steps, method, *, tight=False, backend='numpy', threads=1):
    column = build_case(case, steps, method, _TimedColumn)
    if method == ROS3:
        column.reaction_backend = backend
        column.reaction_threads = threads
    if tight:
        column.rtol, column.atol = 1e-9, 1e-12
    start = perf_counter_ns()
    column.solve(verbose=False)
    elapsed = perf_counter_ns() - start
    stats = column.reaction_solver_stats
    if method == ROS3 and (stats.fallback_calls or stats.last_backend != backend
                           or stats.last_backend_fallback or
                           (backend == 'compiled' and stats.backend_calls != stats.calls)):
        raise RuntimeError(f'{case} failed to use the requested {backend} backend: {stats}')
    work = (asdict(stats) if stats else
            {'rhs_calls': column.rhs_calls, 'rhs_node_evals': column.rhs_calls * column.N})
    return column, {'solve_ns': elapsed, 'step_ns': column.step_ns,
                    'reaction_step_ns': column.reaction_ns, 'work': work}


def _peak_rss():
    import resource

    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if sys.platform == 'darwin' else peak * 1024


def _memory_sample(case, steps, method, *, backend, threads):
    completed = subprocess.run(
        [sys.executable, str(Path(__file__).resolve()), '--case', case,
         '--memory-sample', method, '--memory-steps', str(steps),
         '--backend', backend, '--threads', str(threads)],
        check=True, capture_output=True, text=True)
    return int(completed.stdout.strip())


def _distribution(values):
    q1, median, q3 = np.percentile(values, [25, 50, 75])
    return {'median': float(median), 'q1': float(q1), 'q3': float(q3),
            'iqr': float(q3 - q1)}


def _paired(case, steps, baseline, count, reference, options):
    warm, _ = timed_solve(case, steps, baseline)
    accuracy = accuracy_metrics(warm, reference)
    timed_solve(case, steps, ROS3, **options)
    pairs = []
    for index in range(count):
        order = (baseline, ROS3) if index % 2 == 0 else (ROS3, baseline)
        runs = {}
        for method in order:
            _, runs[method] = timed_solve(case, steps, method, **options)
        pairs.append({'order': order, **runs})
    return {
        'pairs': pairs, 'accuracy': accuracy, 'passes_accuracy': passes_accuracy(case, accuracy),
        'solve_speedup': _distribution([p[baseline]['solve_ns'] / p[ROS3]['solve_ns'] for p in pairs]),
        'reaction_speedup': _distribution([
            sum(p[baseline]['reaction_step_ns']) / sum(p[ROS3]['reaction_step_ns'])
            for p in pairs
        ]),
    }


def _benchmark(case, pairs, options):
    steps, _ = CASES[case]
    reference, _ = timed_solve(case, steps, 'BDF', tight=True)
    check, _ = timed_solve(case, steps, 'LSODA', tight=True)
    ros3, _ = timed_solve(case, steps, ROS3, **options)
    crosscheck = accuracy_metrics(check, reference)
    accuracy = accuracy_metrics(ros3, reference)
    if crosscheck['max'] > 0.02 or not passes_accuracy(case, accuracy):
        raise RuntimeError(f'{case} accuracy gate failed: ROS3={accuracy}, references={crosscheck}')
    result = {
        'steps': steps, 'N': ros3.N, 'S': len(ros3.species),
        'accuracy': accuracy, 'tight_references': crosscheck,
        'peak_process_rss_bytes': {
            method: _memory_sample(case, steps, method, **options) for method in ('LSODA', 'BDF', ROS3)
        },
        'baselines': {},
    }
    for baseline in ('LSODA', 'BDF'):
        result['baselines'][baseline] = _paired(case, steps, baseline, pairs, reference, options)
        comparison = result['baselines'][baseline]
        ratio = comparison['solve_speedup']['median']
        qualifier = 'matched accuracy gate' if comparison['passes_accuracy'] else 'baseline missed accuracy gate'
        print(f'{case}, {steps} steps, {baseline}: {ratio:.2f}x ({qualifier})', flush=True)
    return result


def _year(options):
    if options['backend'] == 'compiled':
        timed_solve('vansjo', 1, ROS3, **options)
    _, result = timed_solve('vansjo', 365, ROS3, **options)
    result.update(steps=365, seconds_per_simulated_year=result['solve_ns'] / 1e9,
                  peak_process_rss_bytes=_peak_rss())
    print(f"vansjo, 365 steps: {result['seconds_per_simulated_year']:.3f} s per simulated year")
    return result


def _environment():
    blas = io.StringIO()
    with redirect_stdout(blas):
        np.show_config()
    cpu = platform.processor()
    if sys.platform == 'darwin':
        try:
            cpu = subprocess.check_output(
                ['sysctl', '-n', 'machdep.cpu.brand_string'], text=True,
                stderr=subprocess.DEVNULL).strip()
        except (subprocess.CalledProcessError, OSError):
            pass
    return {'cpu': cpu, 'os': platform.platform(), 'python': platform.python_version(),
            'numpy': np.__version__, 'scipy': scipy.__version__, 'numpy_build': blas.getvalue(),
            'threads': {name: os.environ.get(name) for name in THREADS}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--case', choices=(*CASES, 'all', 'year'), default='all')
    parser.add_argument('--pairs', type=int, default=10)
    parser.add_argument('--backend', choices=('numpy', 'compiled'), default='numpy')
    parser.add_argument('--threads', type=int, default=1)
    parser.add_argument('--report', type=Path)
    parser.add_argument('--memory-sample', choices=('LSODA', 'BDF', ROS3), help=argparse.SUPPRESS)
    parser.add_argument('--memory-steps', type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error('--pairs must be positive')
    if args.threads < 1:
        parser.error('--threads must be positive')
    options = dict(backend=args.backend, threads=args.threads)
    if args.memory_sample:
        timed_solve(args.case, args.memory_steps, args.memory_sample, **options)
        print(_peak_rss())
        return
    results = {'environment': _environment(), **options}
    if args.case == 'year':
        results['year'] = _year(options)
    else:
        cases = CASES if args.case == 'all' else (args.case,)
        for case in cases:
            results[case] = _benchmark(case, args.pairs, options)
    report = json.dumps(results, indent=2)
    if args.report:
        args.report.write_text(report + '\n', encoding='utf-8')
    else:
        print(report)


if __name__ == '__main__':
    main()
