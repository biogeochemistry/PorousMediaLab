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

from porousmedialab import _time_events
from porousmedialab import _ros3_numba, _ros3_sparse, reaction_ir, reaction_lowering, rosenbrock
from porousmedialab.desolver import ODESolverError


_CACHE = OrderedDict()
_MONO_CACHE = OrderedDict()
_FAILED_BUILDS = OrderedDict()
_CACHE_SIZE = 8
_MAX_ATTEMPTS = np.iinfo(np.int64).max
_FAILURES = {1: 'nonfinite_initial_state', 2: 'attempt_limit', 3: 'step_underflow',
             4: 'nonfinite_base_rhs'}
_TABLEAU = ('_GAMMA', '_C21', '_C31', '_C32', '_M2', '_M3', '_E1', '_E2', '_E3', '_P1', '_P2', '_P3', '_P4')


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
    flags = types.uint8[:, ::1]
    return (doubles, types.float64, types.float64, doubles, flags, types.float64,
            types.float64[::1], types.float64[::1], flags, types.int64, counters, counters, doubles)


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


@lru_cache(maxsize=1)
def _mono_la_digest():
    try:
        source = resources.files('porousmedialab').joinpath('_monolithic_numba.py').read_bytes()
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


def _has_ramps(lowering):
    return lowering.switches and rosenbrock._RAMPS


def _selected_source(lowering):
    mode = _STAGE_LU
    plan = lowering.stage_plan
    enabled = plan is not None and (mode == 'sparse' or (mode == 'auto' and _ros3_sparse.select(plan)))
    driver = _ros3_numba.crossing_driver(lowering.curved) if lowering.crossings else _ros3_numba.SOURCE
    if _has_ramps(lowering):
        driver = _ros3_numba.switch_driver(driver)
    if lowering.crossings:
        if enabled:
            return _compose_source(driver, _ros3_numba.CROSSING_SPARSE_SOURCE,
                                   _ros3_numba.SPARSE_SOURCE, _sparse_source(plan))
        return _compose_source(driver, _ros3_numba.CROSSING_DENSE_SOURCE, _ros3_numba.DENSE_ROUTE_SOURCE)
    if not enabled:
        return _compose_source(driver, _ros3_numba.DENSE_ROUTE_SOURCE)
    return _compose_source(driver, _ros3_numba.SPARSE_SOURCE, _sparse_source(plan))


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


def _monolithic_signature(numba):
    t = numba.types
    f1 = t.float64[::1]
    f2 = t.float64[:, ::1]
    f3 = t.float64[:, :, ::1]
    i1 = t.int64[::1]
    i2 = t.int64[:, ::1]
    b1 = t.boolean[::1]
    b2 = t.boolean[:, ::1]
    u2 = t.uint8[:, ::1]
    f0 = t.float64
    i0 = t.int64
    return (
        f2, f0, f0, f0, f2, u2, i0,          # Y, dt, t0, max_step, P, PG, ph_row
        f2, f2, f2, f2, b2, b2,              # diag_t, sub_t, sup_t, rhs_const, pinned, pinned_eff
        f2, f1, f2,                          # masses, volumes, rate_theta
        b1, i1, i1, f1, f1,                  # is_transported, bc_top_kind, bc_bot_kind, bc_top_val, bc_bot_val
        f2, f2, f1, f1, f2, f1,              # L_face, R_face, q_top, q_bot, exch_weight, exch_c0
        i1, f1, f1, f1, f1, f1, f1,          # res_idx, res_S, res_m0, res_den, res_eps, res_Wsum, res_floor
        f2, f2, f2, f2, f3, f3,              # res_alpha, res_Wirr, C_node0, C_diag, B_res, W_perm
        f2, f2, i1, f1, f1, f1,              # Dz_res, Sc_res, scpiv_res, rhs_z, z_out, dz_accum
        f0, f1, f1, i0,                      # rtol, atol, floor, max_attempts
        i1, i1, i1, i1, i1,                  # perm_y, comp_starts, comp_sizes, blk_offsets, single_idx
        i1, i1, i1, i1, i1,                  # up_comp_starts, up_row_local, up_col_perm, up_row_orig, up_col_orig
        f1, f1, i2, f2, f2, f2, f2, f2, f2,  # LU_buf, G_buf, P_buf, td_d, td_l, td_u, Lo_blk, Up_blk, x_perm
        f2, f2, f2, f2, f2, f2,              # F0, Fc0, Fc2, Fc3, F2, F3
        f2, f2, f2,                          # Y2, Y3, Ynew
        f2, f2, f2, f2, f2, f2, f2,          # K0, K1, K2, K3, w_vec, Cbar, rhs_tmp
        f3, f2, f2, f2, f2,                  # J_chem, R0, R2, R3, dRw
        f1, f1, f1, f1, f1, f1, f1,          # top_flux, top_adv, bot_flux, bot_adv, nonlocal_out, rxn_amounts, rate_amounts
        i1, f1,                              # counters, step_info
    )


def _build_monolithic_dispatcher(numba, key, source, *, disk_cache):
    name = f'pml_mono_{key}'
    path = _cache_file(name, source) if disk_cache else None
    locations = (path, None) if path is not None else (None,)
    sig = _monolithic_signature(numba)
    for location in locations:
        try:
            module = _module(numba, name, source, location, {})
            run = module.monolithic_integrate
            run.compile(sig)
            compiled_now = True if location is None else (sum(run.stats.cache_misses.values()) > 0)
            return module, run, compiled_now
        except BaseException as exc:
            sys.modules.pop(name, None)
            if location is None or not isinstance(exc, OSError):
                raise


def _cached_monolithic_dispatcher(key):
    with _CACHE_LOCK:
        module = _MONO_CACHE.get(key)
        if module is not None:
            _MONO_CACHE.move_to_end(key)
            return module.monolithic_integrate
        failed = _FAILED_BUILDS.get(('monolithic', key))
    if failed is not None:
        raise _Unavailable('backend_compile_failed', failed)
    return None


def _compile_monolithic_cached(numba, lowering, key, template, *, disk_cache):
    run = _cached_monolithic_dispatcher(key)
    if run is not None:
        return run, False
    kernels = (lowering.source
               .replace('def _rhs', '@jit\ndef _rhs')
               .replace('def _rates', '@jit\ndef _rates'))
    source = template + '\n' + kernels
    try:
        module, run, compiled_now = _build_monolithic_dispatcher(
            numba, key, source, disk_cache=disk_cache)
    except OSError as exc:
        raise _Unavailable('backend_compile_failed', str(exc)) from exc
    except (numba.core.errors.NumbaError, RuntimeError) as exc:
        with _CACHE_LOCK:
            _FAILED_BUILDS['monolithic', key] = str(exc)
            if len(_FAILED_BUILDS) > _CACHE_SIZE:
                _FAILED_BUILDS.popitem(last=False)
        raise _Unavailable('backend_compile_failed', str(exc)) from exc
    with _CACHE_LOCK:
        _MONO_CACHE[key] = module
        _MONO_CACHE.move_to_end(key)
        if len(_MONO_CACHE) > _CACHE_SIZE:
            stale = _MONO_CACHE.popitem(last=False)[1]
            sys.modules.pop(stale.__name__, None)
    return run, compiled_now


def _monolithic_tableau_digest():
    from porousmedialab import _monolithic
    return (_monolithic.GAMMA, _monolithic.A, _monolithic.C, _monolithic.M_VEC, _monolithic.B_VEC)


def _monolithic_dispatcher(numba, lowering, clipped=False):
    """Compile or retrieve the cached monolithic Rodas3 Numba dispatcher."""
    from porousmedialab import _monolithic_checks
    template = _monolithic_checks.driver(clipped, bool(lowering.crossings)) + (lowering.own_rates if clipped else '')
    la_digest = _mono_la_digest()
    power_digest = _power_digest()
    key = sha256(repr(('monolithic', lowering.key, _template_digest(template),
                       _monolithic_tableau_digest(), la_digest, power_digest)).encode()).hexdigest()
    run = _cached_monolithic_dispatcher(key)
    if run is not None:
        return run, key, False
    with _CACHE_LOCK:
        lock = _BUILD_LOCKS.get(('mono', key))
        if lock is None:
            lock = _BUILD_LOCKS[('mono', key)] = Lock()
    with lock:
        run, compiled_now = _compile_monolithic_cached(
            numba, lowering, key, template,
            disk_cache=(power_digest is not None and la_digest is not None))
        return run, key, compiled_now


def _monolithic_lowering(model, program):
    cached = model.dynamic_functions.get('monolithic_lowering')
    if cached is None or cached[0] is not program:
        cached = program, reaction_lowering.lower(program, tuple(model.species), include_rates=True)
        model.dynamic_functions['monolithic_lowering'] = cached
    return cached[1]


def _time_row(model):
    texts = model._rate_texts(model._reaction_dcdt())
    return tuple(model.species).index('TIME') if _time_events.plan(model, texts) else None


def _lowering(model, program):
    cached = model.dynamic_functions.get('reaction_lowering')
    if cached is None or cached[0] is not program:
        cached = program, reaction_lowering.lower(program, tuple(model.species), time_row=_time_row(model))
        model.dynamic_functions['reaction_lowering'] = cached
    return cached[1]


def prepare(model) -> None:
    """Warm the configured ROS3 or monolithic dispatcher without advancing the model."""
    model._validate_ph_coupling()
    model._validate_coupling()
    monolithic = getattr(model, 'coupling', 'operator_split') == 'monolithic'
    try:
        numba = None if (model.ph_coupling == 'implicit' and not monolithic) else _import_numba()
        snapshot = model._reaction_setup_snapshot()
        snapshot._expression_check()
        program = snapshot._compile_reaction_program(snapshot._reaction_dcdt())
        constants = snapshot._reaction_constants()
        reaction_ir.validate_constants(constants, snapshot.N)
        lowering = reaction_lowering.lower(program, tuple(snapshot.species), include_rates=monolithic,
                                           time_row=None if monolithic else _time_row(snapshot))
        lowering.params(constants, snapshot.N)
        if monolithic:
            from porousmedialab import _monolithic
            clipped = any(_monolithic.clip_rows(snapshot, program, kind) for kind in ('clip', 'raise'))
            _, key, _ = _monolithic_dispatcher(numba or _import_numba(), lowering, clipped)
            model._monolithic_last_dispatcher_key = key
        else:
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
    raise _failure(node, failures, clocks, dt)


def _failure(node, failures, clocks, dt):
    code, _, _, row, column = failures[node, :5]
    if code == 5:
        return rosenbrock.SingularTangent(int(node), int(row), int(column))
    t, step = clocks[node]
    hint = '. Increase ode_max_substeps to allow more attempts.' if code == 2 else ''
    return ODESolverError(
        f'batched_stiff: {_FAILURES[code]} at node {node}, t={t:.17g}, h={step:.17g}, dt={dt:.17g}{hint}')


def _first_pass(work, failures, clocks, dt):
    """Describe the first pass of the nodes that failed in it for the solver with ramps."""
    nodes = np.flatnonzero(failures[:, 0])
    errors = {node: (_FAILURES.get(failures[node, 0], 'nonfinite_base_rhs'), _failure(node, failures, clocks, dt))
              for node in nodes}
    return rosenbrock.FirstPass(nodes, errors, failures[nodes, 5:].T, work[nodes, 3], work[:, 6] > 0)


def _accumulate(work, totals, max_node_attempts):
    rhs, jac, lu, tries, accepted, rejected, positivity, unresolved = map(int, totals)
    work.rhs_calls += rhs
    work.rhs_node_evals += rhs
    work.jac_calls += jac
    work.jac_node_evals += jac
    work.lu_node_factors += lu
    work.node_attempts += tries
    work.node_accepted += accepted
    work.node_rejected += rejected
    work.node_positivity_rejected += positivity
    work.node_crossing_unresolved += unresolved
    work.max_node_attempts = max_node_attempts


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


def _check_initial(Y, dt):
    invalid = np.flatnonzero(~np.isfinite(Y).all(axis=0))
    if invalid.size:
        raise ODESolverError(
            f'batched_stiff: nonfinite_initial_state at node {invalid[0]}, t=0, h={dt:.17g}, dt={dt:.17g}')


def _repeat_with_ramps(model, program, Y0, Y, constants, counts, settings, compiled):
    """Solve the nodes that failed in the compiled first pass with NumPy, and clear their failures."""
    work, failures, clocks = compiled
    if not failures[:, 0].any():
        return
    dt, max_step, rtol, atol, lower, marks = settings
    first = _first_pass(work, failures, clocks, dt)
    floor_state = model.__dict__.get('_time_event_entry', Y0)
    try:
        result, _ = rosenbrock.integrate(
            program, Y0, dt, constants, rtol=rtol, atol=atol, max_attempts=model.ode_max_substeps, counts=counts,
            lower=lower, repeat_lower=model._positivity_floor(floor_state, clip=False),
            marks=marks, first=first, max_step=max_step)
    except Exception:
        # A call that fails counts its restarts only, as if the compiled solver had made all of it.
        vars(counts).update(vars(rosenbrock._Work(
            node_repeated=counts.node_repeated, clip_pass_rejected=counts.clip_pass_rejected)))
        raise
    Y[:, first.nodes] = result[:, first.nodes]
    failures[:, 0] = 0


def _native_time_arguments(model, program, lowering, params):
    limits = model.__dict__.get('_time_event_limits')
    if lowering.time_row is not None and limits is not None:
        params = params.copy()
        params[-2], params[-1] = limits
        program = program._limit_time(lowering.time_row, limits)
    return program, params


def integrate(model, program, Y0, constants, counts, clip=True, max_step=np.inf):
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
    _check_initial(Y, dt)
    size = Y.shape[1]
    params, guards = _live_params(model, lowering, constants, size)
    program, params = _native_time_arguments(model, program, lowering, params)
    floor_state = model.__dict__.get('_time_event_entry', Y0)
    threads = model.reaction_threads
    run = _dispatcher(numba, lowering, threads > 1)
    lower = model._positivity_floor(floor_state, clip=clip)
    work = np.zeros((size, 9), dtype=np.int64)
    failures = np.zeros((size, 8), dtype=np.int64)
    clocks = np.zeros((size, 2))
    rtol, atol, marks = float(model.rtol), model._reaction_atol(), model._reaction_marks(program)

    def advance(states, parameters, guard_rows, floor, counters, status, times):
        args = (states, dt, max_step, parameters, guard_rows, rtol, atol, floor, marks,
                model.ode_max_substeps, counters, status, times)
        if threads == 1:
            run(*args)
        else:
            _run_parallel(numba, threads, run, args)

    advance(Y, params, guards, lower, work, failures, clocks)
    repeated = {}
    codes = failures[:, 0]
    if _has_ramps(lowering):
        _repeat_with_ramps(model, program, Y0, Y, constants, counts, (dt, max_step, rtol, atol, lower, marks),
                           (work, failures, clocks))
    if clip and codes.any() and work[:, 6].any():
        repeat_lower = model._positivity_floor(model.__dict__.get('_time_event_entry', Y0), clip=False)
        counts.clip_pass_rejected = not np.array_equal(lower, repeat_lower)
        stopped = np.flatnonzero(((codes == 2) | (codes == 3)) & (work[:, 6] > 0))
        if counts.clip_pass_rejected and stopped.size:
            states = np.ascontiguousarray(Y0[:, stopped], dtype=np.float64)
            retry_work = np.zeros_like(work[stopped])
            retry_failures = np.zeros_like(failures[stopped])
            retry_clocks = np.zeros_like(clocks[stopped])
            retry_work[:, 8] = 1
            advance(states, np.ascontiguousarray(params[:, stopped]),
                    np.ascontiguousarray(guards[:, stopped]), repeat_lower,
                    retry_work, retry_failures, retry_clocks)
            repeated = {int(node): _FAILURES[codes[node]] for node in stopped}
            Y[:, stopped] = states
            work[stopped] += retry_work
            failures[stopped] = retry_failures
            clocks[stopped] = retry_clocks
    totals = work.sum(axis=0)
    # Restarts count even when another backend supplies the result.
    counts.node_repeated += int(totals[-1])
    _raise_failure(failures, clocks, dt)
    counts.repeated.update(repeated)
    _accumulate(counts, totals[:-1], max(counts.max_node_attempts, int(work[:, 3].max(initial=0))))
    return Y, counts
