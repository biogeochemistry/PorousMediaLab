"""Optional Numba backend for pointwise, batched stiff reactions."""

from collections import OrderedDict
from contextlib import suppress
from functools import lru_cache, partial
from hashlib import sha256
from importlib import import_module, resources
from pathlib import Path
from tempfile import NamedTemporaryFile
from threading import Lock
from types import ModuleType
from weakref import WeakValueDictionary
from math import copysign
import os
import re
import sys

import numpy as np

from porousmedialab import _ros3_numba, _ros3_sparse, reaction_ir, reaction_lowering, rosenbrock
from porousmedialab.desolver import ODESolverError


_CACHE = OrderedDict()
_FAILED_BUILDS = OrderedDict()
_CACHE_SIZE = 8
_MAX_ATTEMPTS = np.iinfo(np.int64).max
_FAILURES = {1: 'nonfinite_initial_state', 2: 'attempt_limit', 3: 'step_underflow',
             4: 'nonfinite_base_rhs'}
_TABLEAU = ('_GAMMA', '_C21', '_C31', '_C32', '_M2', '_M3', '_E1', '_E2', '_E3')


def _reset_cache_locks():
    global _CACHE_LOCK, _BUILD_LOCKS
    _CACHE_LOCK = Lock()
    _BUILD_LOCKS = WeakValueDictionary()


_reset_cache_locks()
if hasattr(os, 'register_at_fork'):
    os.register_at_fork(after_in_child=_reset_cache_locks)


class _Unavailable(RuntimeError):
    def __init__(self, reason, detail=''):
        self.reason, self.detail = reason, detail
        super().__init__(f'{reason}: {detail}' if detail else reason)


def _import_numba():
    try:
        numba = import_module('numba')
    except ModuleNotFoundError as exc:
        reason = 'backend_not_installed' if exc.name == 'numba' else 'backend_incompatible'
        raise _Unavailable(reason, str(exc)) from exc
    except (ImportError, OSError, RuntimeError, AttributeError) as exc:
        raise _Unavailable('backend_incompatible', str(exc)) from exc
    version = re.match(r'(\d+)\.(\d+)', numba.__version__)
    if version is None or tuple(map(int, version.groups())) < (0, 61):
        raise _Unavailable('backend_incompatible', f'Numba {numba.__version__} requires >=0.61')
    if numba.config.DISABLE_JIT:
        raise _Unavailable('backend_incompatible', 'Numba JIT is disabled')
    return numba


def available() -> bool:
    """Return whether a supported Numba installation can be imported."""
    try:
        _import_numba()
    except _Unavailable:
        return False
    return True


def _cache_root():
    configured = os.environ.get('NUMBA_CACHE_DIR') or os.environ.get('XDG_CACHE_HOME')
    if configured:
        base = Path(configured).expanduser()
    else:
        base = Path.home() / ('Library/Caches' if sys.platform == 'darwin' else '.cache')
    return (base / 'porousmedialab' / reaction_lowering._SCHEMA).resolve()


def _cache_file(name, source):
    temporary = None
    try:
        directory = _cache_root()
        path = directory / (name + '.py')
        directory.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(mode='w', encoding='utf-8', dir=directory, delete=False) as file:
            temporary = Path(file.name)
            if source is not None:
                file.write(source)
        if source is not None and (not path.is_file() or path.read_text(encoding='utf-8') != source):
            os.replace(temporary, path)
        return path
    except (OSError, UnicodeError, RuntimeError):
        return None
    finally:
        if temporary is not None:
            with suppress(OSError):
                temporary.unlink(missing_ok=True)


def engine_info() -> dict:
    """Describe the optional engine and its writable generated-source cache."""
    try:
        numba = _import_numba()
    except _Unavailable:
        return dict(name='numba', version=reaction_lowering._SCHEMA, numba=None, cache_dir=None)
    probe = _cache_file('pml_ros3', None)
    return dict(name='numba', version=reaction_lowering._SCHEMA, numba=numba.__version__,
                cache_dir=str(probe.parent) if probe is not None else None)


def _module(numba, name, source, path, tableau):
    module = ModuleType(name)
    module.__file__ = str(path) if path is not None else f'<{name}>'
    module._ready_modes = {}
    options = dict(cache=path is not None, error_model='numpy', nogil=True, fastmath=False)
    module.__dict__.update(
        np=np, prange=numba.prange, jit=partial(numba.njit, **options),
        parallel_jit=partial(numba.njit, parallel=True, **options),
        **tableau,
    )
    sys.modules[name] = module
    try:
        exec(compile(source, module.__file__, 'exec'), module.__dict__)
    except Exception:
        sys.modules.pop(name, None)
        raise
    return module


def _signature(numba):
    types = numba.types
    doubles = types.float64[:, ::1]
    counters = types.int64[:, ::1]
    return (doubles, types.float64, doubles, types.uint8[:, ::1], types.float64,
            types.float64[::1], types.float64[::1], types.int64, counters, counters, doubles)


def _compile_dispatcher(numba, module, parallel):
    run = module.integrate_parallel if parallel else module.integrate_serial
    run.compile(_signature(numba))
    return run


def _build_dispatcher(numba, key, source, parallel, tableau, *, disk_cache):
    name = f'pml_ros3_{key}'
    path = _cache_file(name, source) if disk_cache else None
    locations = (path, None) if path is not None else (None,)
    for location in locations:
        try:
            module = _module(numba, name, source, location, tableau)
            return module, _compile_dispatcher(numba, module, parallel)
        except BaseException as exc:
            sys.modules.pop(name, None)
            if location is None or not isinstance(exc, OSError):
                raise


def _rebuild_mode(numba, source, parallel, tableau, previous):
    name = previous.__name__
    try:
        module = _module(numba, name, source, None, tableau)
        run = _compile_dispatcher(numba, module, parallel)
    except BaseException:
        sys.modules[name] = previous
        raise
    # Keep the other mode's existing machine code.
    module._ready_modes.update(previous._ready_modes)
    return module, run


@lru_cache(maxsize=1)
def _power_digest():
    try:
        source = resources.files('porousmedialab').joinpath('_ros3_power.py').read_bytes()
    except (OSError, RuntimeError, TypeError):
        return None
    return sha256(source).hexdigest()


@lru_cache(maxsize=_CACHE_SIZE)
def _template_digest(template):
    return sha256(template.encode()).hexdigest()


def _cache_key(lowering, template, tableau, power_digest):
    return sha256(repr((lowering.key, _template_digest(template), tableau, power_digest)).encode()).hexdigest()


def _cached_dispatcher(key, parallel):
    with _CACHE_LOCK:
        failure_key = key, parallel
        detail = _FAILED_BUILDS.get(failure_key)
        if detail is not None:
            _FAILED_BUILDS.move_to_end(failure_key)
            raise _Unavailable('backend_compile_failed', detail)
        module = _CACHE.get(key)
        if module is None:
            return None, None
        _CACHE.move_to_end(key)
        return module, module._ready_modes.get(parallel)


def _remember_dispatcher(key, module, parallel, run):
    with _CACHE_LOCK:
        module._ready_modes[parallel] = run
        _CACHE[key] = module
        _CACHE.move_to_end(key)
        if len(_CACHE) > _CACHE_SIZE:
            # A different thread may be compiling the other mode of an existing
            # module. Keep its module registered until that build finishes.
            for candidate in _CACHE:
                lock = _BUILD_LOCKS.get(candidate)
                if candidate == key or lock is None or not lock.locked():
                    stale = _CACHE.pop(candidate)
                    sys.modules.pop(stale.__name__, None)
                    break


def _compile_mode(numba, lowering, template, tableau, key, parallel, module, *, disk_cache):
    if module is not None and parallel not in module._ready_modes:
        try:
            return module, _compile_dispatcher(numba, module, parallel)
        except OSError:
            # Numba can register an overload before saving it. Discard that
            # dispatcher for this mode, even if the memory retry fails.
            with _CACHE_LOCK:
                module._ready_modes[parallel] = None
    kernels = lowering.source.replace('def _rhs', '@jit\ndef _rhs')
    source = template + '\n' + kernels
    if module is None:
        return _build_dispatcher(numba, key, source, parallel, tableau, disk_cache=disk_cache)
    return _rebuild_mode(numba, source, parallel, tableau, module)


def _compile_cached(numba, lowering, template, tableau, key, parallel, *, disk_cache):
    module, run = _cached_dispatcher(key, parallel)
    if run is not None:
        return run
    try:
        module, run = _compile_mode(numba, lowering, template, tableau, key, parallel, module,
                                    disk_cache=disk_cache)
    except OSError as exc:
        raise _Unavailable('backend_compile_failed', str(exc)) from exc
    except (numba.core.errors.NumbaError, RuntimeError) as exc:
        with _CACHE_LOCK:
            _FAILED_BUILDS[key, parallel] = str(exc)
            if len(_FAILED_BUILDS) > _CACHE_SIZE:
                _FAILED_BUILDS.popitem(last=False)
        raise _Unavailable('backend_compile_failed', str(exc)) from exc
    _remember_dispatcher(key, module, parallel, run)
    return run


_STAGE_LU = 'auto'  # private: 'auto' | 'dense' | 'sparse' (tests, emergency escape)


def _selected_source(lowering):
    mode = _STAGE_LU
    plan = lowering.stage_plan
    enabled = plan is not None and (mode == 'sparse' or (mode == 'auto' and _ros3_sparse.select(plan)))
    if not enabled:
        return _compose_source(_ros3_numba.SOURCE, _ros3_numba.DENSE_ROUTE_SOURCE)
    return _compose_source(_ros3_numba.SOURCE, _ros3_numba.SPARSE_SOURCE, _sparse_source(plan))


@lru_cache(maxsize=_CACHE_SIZE)
def _compose_source(*parts):
    return ''.join(parts)


@lru_cache(maxsize=8)
def _sparse_source(plan):
    return _ros3_sparse.source(plan)


def _dispatcher(numba, lowering, parallel):
    template = _selected_source(lowering)
    tableau = {name: getattr(rosenbrock, name) for name in _TABLEAU}
    power_digest = _power_digest()
    key = _cache_key(lowering, template, tableau, power_digest)
    _, run = _cached_dispatcher(key, parallel)
    if run is not None:
        return run
    with _CACHE_LOCK:
        lock = _BUILD_LOCKS.get(key)
        if lock is None:
            lock = _BUILD_LOCKS[key] = Lock()
    with lock:
        return _compile_cached(numba, lowering, template, tableau, key, parallel,
                               disk_cache=power_digest is not None)


def _lowering(model, program):
    cached = model.dynamic_functions.get('reaction_lowering')
    if cached is None or cached[0] is not program:
        cached = program, reaction_lowering.lower(program, tuple(model.species))
        model.dynamic_functions['reaction_lowering'] = cached
    return cached[1]


def prepare(model) -> None:
    """Warm the configured ROS3 dispatcher without advancing the model."""
    model._validate_ph_coupling()
    try:
        numba = None if model.ph_coupling == 'implicit' else _import_numba()
        snapshot = model._reaction_setup_snapshot()
        snapshot._expression_check()
        program = snapshot._compile_reaction_program(snapshot._reaction_dcdt())
        constants = snapshot._reaction_constants()
        reaction_ir.validate_constants(constants, snapshot.N)
        lowering = reaction_lowering.lower(program, tuple(snapshot.species))
        lowering.params(constants, snapshot.N)
        _dispatcher(numba or _import_numba(), lowering, snapshot.reaction_threads > 1)
    except _Unavailable as exc:
        raise RuntimeError(str(exc)) from None


def _run_parallel(numba, threads, run, args):
    previous = numba.get_num_threads()
    active = min(threads, args[0].shape[1], numba.config.NUMBA_NUM_THREADS)
    numba.set_num_threads(active)
    try:
        run(*args)
    finally:
        numba.set_num_threads(previous)


def _raise_failure(failures, clocks, dt):
    failed = np.flatnonzero(failures[:, 0])
    if not failed.size:
        return
    initial = failed[failures[failed, 0] == 1]
    node = initial[0] if initial.size else min(failed, key=lambda n: (*failures[n, 1:3], n))
    code, _, _, row, column = failures[node]
    if code == 5:
        raise rosenbrock.SingularTangent(int(node), int(row), int(column))
    t, step = clocks[node]
    hint = '. Increase ode_max_substeps to allow more attempts.' if code == 2 else ''
    raise ODESolverError(
        f'batched_stiff: {_FAILURES[code]} at node {node}, t={t:.17g}, h={step:.17g}, dt={dt:.17g}{hint}')


def _accumulate(work, counts):
    rhs, jac, lu, tries, accepted, rejected, positivity = map(int, counts.sum(axis=0))
    work.rhs_calls += rhs
    work.rhs_node_evals += rhs
    work.jac_calls += jac
    work.jac_node_evals += jac
    work.lu_node_factors += lu
    work.node_attempts += tries
    work.node_accepted += accepted
    work.node_rejected += rejected
    work.node_positivity_rejected += positivity
    work.max_node_attempts = int(counts[:, 3].max(initial=0))


def _same_value(value, stored):
    # Bitwise identity of one bound value: Python type, dtype, shape and bytes.
    kind = type(value)
    if kind is not type(stored):
        return False
    if kind is float:
        return value == stored and (value != 0.0 or copysign(1.0, value) == copysign(1.0, stored))
    if kind is int or kind is bool:
        return value == stored
    return (value.dtype == stored.dtype and value.shape == stored.shape
            and value.tobytes() == stored.tobytes())


def _stored_value(value):
    kind = type(value)
    if kind is float or kind is int or kind is bool:
        return value
    if (kind is np.ndarray or isinstance(value, np.generic)) and not value.dtype.hasobject:
        return value.copy()
    return None


def _live_params(model, lowering, constants, size):
    """Reuse packed parameters while every bound value is bitwise unchanged.

    Validity relies on ``Lowering.pack`` reading only ``bound``, ``size``, and
    immutable fields of the frozen ``Lowering``.
    """
    bound = lowering.bind(constants, size)
    functions = model.dynamic_functions
    cached = functions.get('reaction_params')
    if (bound is not None and cached is not None and cached[0] is lowering and cached[1] == size
            and len(bound) == len(cached[2]) and all(map(_same_value, bound, cached[2]))):
        return cached[3], cached[4]
    params, guards = lowering.pack(bound, size)
    stored = None if bound is None else tuple(map(_stored_value, bound))
    if stored is None or any(value is None for value in stored):
        functions.pop('reaction_params', None)
    else:
        functions['reaction_params'] = lowering, size, stored, params, guards
    return params, guards


def integrate(model, program, Y0, constants, counts):
    """Advance the raw states using the model's compiled backend configuration."""
    numba = _import_numba()
    if model.ode_max_substeps > _MAX_ATTEMPTS:
        raise _Unavailable('backend_incompatible', 'ode_max_substeps exceeds int64')
    lowering = _lowering(model, program)
    Y = np.array(Y0, dtype=np.float64, copy=True, order='C')
    if not Y.size:
        counts.max_node_attempts = 0
        return Y, counts
    dt = float(model.dt)
    invalid = np.flatnonzero(~np.isfinite(Y).all(axis=0))
    if invalid.size:
        raise ODESolverError(
            f'batched_stiff: nonfinite_initial_state at node {invalid[0]}, t=0, h={dt:.17g}, dt={dt:.17g}')
    size = Y.shape[1]
    params, guards = _live_params(model, lowering, constants, size)
    threads = model.reaction_threads
    run = _dispatcher(numba, lowering, threads > 1)
    lower = model._positivity_floor(Y)
    work = np.zeros((size, 7), dtype=np.int64)
    failures = np.zeros((size, 5), dtype=np.int64)
    clocks = np.zeros((size, 2))
    args = (Y, dt, params, guards, float(model.rtol), model._reaction_atol(), lower,
            model.ode_max_substeps, work, failures, clocks)
    if threads == 1:
        run(*args)
    else:
        _run_parallel(numba, threads, run, args)
    _raise_failure(failures, clocks, dt)
    _accumulate(counts, work)
    return Y, counts
