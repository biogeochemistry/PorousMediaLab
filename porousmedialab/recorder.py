"""Streaming-run recorder for PorousMediaLab models.

Captures concentration snapshots at a configurable stride alongside an
every-step conservation and solver-telemetry ledger, without storing
``StepReport`` objects unless explicitly requested.
"""

from dataclasses import fields as _dataclass_fields
from types import MappingProxyType

import numpy as np

from porousmedialab import _monolithic, rosenbrock, units as _units_module
from porousmedialab.lab import Lab, StepReport, _positive_int


_STEP_TERMS = ('t0', 't1', 'dt', 'step_index', 'clamp_count')
_SPECIES_ARRAY_TERMS = (
    'inventory_start', 'inventory_end',
    'reaction_amounts', 'clamp_amounts', 'henry_amounts', 'acid_base_amounts',
)
_SPECIES_SCALAR_TERMS = (
    'top_flux', 'top_advective', 'bottom_flux', 'bottom_advective', 'nonlocal_',
    'clamp_counts', 'reservoir_top', 'reservoir_delta', 'reservoir_source',
)
_SPECIES_TERMS = _SPECIES_ARRAY_TERMS + _SPECIES_SCALAR_TERMS
_RATE_TERMS = ('rate_amounts',)
_ALL_LEDGER_TERMS = _STEP_TERMS + _SPECIES_TERMS + _RATE_TERMS

_CLAMP_SUMMARY_FIELDS = ('beyond_tolerance', 'max_correction', 'floor_lifts', 'ceiling_clips')
_REACTION_STATS_FIELDS = tuple(
    (f.name, isinstance(f.default, (int, float)) and not isinstance(f.default, bool))
    for f in _dataclass_fields(rosenbrock.ReactionSolverStats)
)
_MONOLITHIC_STATS_FIELDS = tuple(
    (f.name, isinstance(f.default, (int, float)) and not isinstance(f.default, bool))
    for f in _dataclass_fields(_monolithic.MonolithicSolverStats)
)

_SEDIMENT_TERMS = (
    'inventory_change', 'top_flux', 'bottom_flux', 'nonlocal_',
    'reaction', 'clamp', 'henry', 'acid_base', 'residual',
)
_RESERVOIR_TERMS = ('reservoir_delta', 'top_flux', 'nonlocal_', 'source', 'residual')
_COMBINED_TERMS = (
    'inventory_change', 'reservoir_delta', 'source', 'bottom_flux',
    'reaction', 'clamp', 'henry', 'acid_base', 'residual',
)
_BUDGET_SCOPES = ('sediment', 'reservoir', 'combined')


def _validate_streaming_model(model):
    if not isinstance(model, Lab) or type(model) is Lab:
        raise TypeError(f"Recorder() needs a Batch or Column model, got {type(model).__name__}")
    if not model.streaming:
        raise RuntimeError(
            "Recorder() requires streaming=True. History models store every step: "
            "use to_xarray() or to_dataframe()"
        )


def _require_bool(value, name):
    if not isinstance(value, (bool, np.bool_)):
        raise ValueError(f"{name} must be True or False, got {value!r}")
    return bool(value)


def _requested_names(species):
    names = [species] if isinstance(species, str) else species
    try:
        names = list(dict.fromkeys(names))
    except TypeError:
        raise TypeError(f"species must be a name or an iterable of names, got {species!r}") from None
    if not names:
        raise ValueError("species selection is empty")
    for name in names:
        if not isinstance(name, str):
            raise TypeError(f"species must be a name or an iterable of names, got {name!r}")
    return names


def _concentration_order(model):
    names = [name for name in model.species if name != 'TIME']
    names.extend(vars(model).get('diagnostics', {}))
    return names


def _recordable_order(model):
    names = [name for name in model.species if name != 'TIME']
    if model._has_acid_base() and 'pH' not in model.species:
        names.append('pH')
    names.extend(vars(model).get('diagnostics', {}))
    return names


def _concentration_unit(units_dict, name):
    if name in ('Temperature', 'pH'):
        return None
    return units_dict.get('concentration')


def _coordinate_attrs(units_dict, axis):
    time_unit = units_dict.get('time')
    attrs = {'time': {'long_name': 'Time', **({} if time_unit is None else {'units': time_unit})}}
    if axis == 'x':
        length_unit = units_dict.get('length')
        attrs['x'] = {'long_name': 'Depth', **({} if length_unit is None else {'units': length_unit})}
    elif axis == 'cell':
        attrs['cell'] = {'long_name': 'Cell'}
    return attrs


def _read_profile(model, name, *, initial_unstarted=False):
    diagnostics = vars(model).get('diagnostics', {})
    if initial_unstarted and (name == 'pH' or name in diagnostics):
        return np.full(model.N, np.nan, dtype=np.float64)
    if name in model.species and name != 'TIME':
        return np.array(model.species[name]['concentration'][:, -1], dtype=np.float64, copy=True)
    if name in diagnostics:
        return np.array(diagnostics[name]['concentration'][:, -1], dtype=np.float64, copy=True)
    return None


def _extract_stats_row(stats_obj, field_spec):
    if stats_obj is None:
        return [np.nan if is_num else None for _, is_num in field_spec]
    return [float(getattr(stats_obj, name)) if is_num else getattr(stats_obj, name)
            for name, is_num in field_spec]


def _copy_amount(value, is_batch):
    if is_batch:
        return np.array(value, dtype=np.float64, copy=True)
    return float(value)


def _scalar_value(value):
    return float(value.item()) if isinstance(value, np.ndarray) else float(value)


def _select_recorder_dataframe_items(recorder, species, include):
    available = recorder._names
    if species is None:
        names = list(available)
    else:
        names = _requested_names(species)
        for name in names:
            if name not in available:
                label = 'species' if include == 'species' else 'name'
                raise ValueError(f"Unknown {label} {name!r}. Available: {', '.join(available) or 'none'}")
    return [
        (name, recorder.concentration(name), recorder._kinds[name], recorder._name_units[name])
        for name in names
    ]


class Recorder:
    """Record snapshots and per-step conservation ledgers for a streaming model.

    Memory scales as ``8 * N * n_names * (steps // every + 1)`` bytes for
    profile snapshots and approximately
    ``8 * steps * (14 * n_species * Nb + 3 * n_reservoir + n_rates + 40)``
    bytes for the every-step ledger, where ``Nb`` is ``N`` for ``Batch`` and
    ``1`` for ``Column``. Pass ``species`` to bound both.

    The snapshot stride uses the absolute ``step_index`` (``step_index % every == 0``),
    so a resumed run stays aligned with an uninterrupted run. The final step
    is snapshotted only when its index is divisible by ``every``; choose
    ``every=1`` or a step count divisible by ``every`` to include the endpoint.

    Args:
        model (Batch | Column): Streaming model instance (``streaming=True``).
        species (str | Iterable[str] | None): Optional subset of recordable
            names (physical species, ``'pH'`` when acid-base is active, and
            diagnostics). Defaults to all exported concentrations.
        every (int): Positive integer snapshot stride on ``step_index``.
            The ledger still records every step regardless of ``every``.
        keep_reports (bool): If True, retain ``StepReport`` objects in
            ``reports``. Keep False (default) when pickling is needed.
    """

    def __init__(self, model, species=None, *, every=1, keep_reports=False):
        _validate_streaming_model(model)
        every = _positive_int(every, 'every')
        keep_reports = _require_bool(keep_reports, 'keep_reports')

        recordable = _recordable_order(model)
        selection = self._parse_selection(species, recordable)
        self._init_metadata(model, every=every, keep_reports=keep_reports, selection=selection)

        if selection is None:
            initial_names = tuple(_concentration_order(model))
        else:
            initial_names = tuple(name for name in recordable if name in selection)
        physical = set(model._physical_species())
        self._init_storage(
            names=initial_names,
            ledger_species=tuple(name for name in initial_names if name in physical),
            names_locked=False,
            model=model,
        )
        self._frontier = int(model.step_index)
        self._record_initial_snapshot(model)

    @staticmethod
    def _parse_selection(species, recordable):
        if species is None:
            return None
        requested = _requested_names(species)
        available_set = set(recordable)
        for name in requested:
            if name not in available_set:
                raise ValueError(f"Unknown species {name!r}. Available: {', '.join(recordable) or 'none'}")
        return frozenset(requested)

    def _init_metadata(self, model, *, every, keep_reports, selection, from_reports=False):
        self._model = model
        self._model_class = type(model).__name__
        self._N = int(model.N)
        axis, axis_values = model._export_axis()
        self._axis = axis
        self._axis_values = None if axis_values is None else np.array(axis_values, copy=True)
        self._is_batch = axis != 'x'
        self._x = np.array(model.x, dtype=np.float64, copy=True) if axis == 'x' else None
        if axis == 'x':
            porosity = model.porosity
            self._porosity = (None if porosity is None
                              else np.array(np.broadcast_to(porosity, (self._N,)), dtype=np.float64, copy=True))
            self._control_volumes = np.array(model.control_volumes, dtype=np.float64, copy=True)
        else:
            self._porosity = None
            self._control_volumes = None
        self._units = dict(model.units)
        self._coordinate_attrs = _coordinate_attrs(self._units, axis)
        self._balance_unit = _units_module.join(*(self._units.get(k) for k in model._BALANCE_UNIT_KEYS))
        self._every = every
        self._keep_reports = keep_reports
        self._selection = selection
        self._from_reports = from_reports
        self._frozen_dataset_attrs = None

    def _init_storage(self, *, names, ledger_species, names_locked, model):
        diagnostics = vars(model).get('diagnostics', {})
        self._names = tuple(names)
        self._names_locked = names_locked
        self._ledger_species = tuple(ledger_species)
        self._kinds = {name: ('diagnostic' if name in diagnostics else 'species') for name in self._names}
        self._name_units = {name: _concentration_unit(self._units, name) for name in self._names}

        self._snap_times = []
        self._snap_steps = []
        self._snap_data = {name: [] for name in self._names}
        self._init_ledger_storage()

    def _init_ledger_storage(self):
        self._step_data = {term: [] for term in _STEP_TERMS}
        self._species_data = {term: {name: [] for name in self._ledger_species} for term in _SPECIES_TERMS}
        self._rate_names = []
        self._rate_first_idx = {}
        self._rate_data = {}
        self._clamp_summary = {name: [] for name in _CLAMP_SUMMARY_FIELDS}
        self._has_reaction_stats = []
        self._reaction_stats = {name: [] for name, _ in _REACTION_STATS_FIELDS}
        self._has_monolithic_stats = []
        self._monolithic_stats = {name: [] for name, _ in _MONOLITHIC_STATS_FIELDS}
        self._reports = []

    def _record_initial_snapshot(self, model):
        unstarted = not model._stream_started
        self._snap_times.append(float(model.current_time))
        self._snap_steps.append(int(model.step_index))
        for name in self._names:
            self._snap_data[name].append(_read_profile(model, name, initial_unstarted=unstarted))

    @classmethod
    def from_reports(cls, model, reports):
        """Construct a ledger-only Recorder by replaying stored StepReports.

        Snapshots are not captured, so ``concentration()``, ``to_xarray()``,
        ``to_dataframe()`` and ``to_netcdf()`` raise ``ValueError`` until live
        snapshots exist. For reservoir species, ``reservoir_source`` is
        derived as ``reservoir_delta - top_flux - nonlocal_`` because the
        historical external source ``S`` is not stored on ``StepReport``; as a
        result, the reservoir residual of a replayed Recorder is zero by
        construction.

        Args:
            model (Batch | Column): Streaming model supplying metadata.
            reports (Iterable[StepReport]): Sequence of committed reports.

        Returns:
            Recorder: Recorder populated with the replayed ledger.
        """
        _validate_streaming_model(model)
        recorder = cls.__new__(cls)
        recorder._init_metadata(model, every=1, keep_reports=False, selection=None, from_reports=True)
        recorder._frontier = 0

        report_list = list(reports)
        for report in report_list:
            if not isinstance(report, StepReport):
                raise TypeError(
                    f"append() expects the StepReport returned by step(), got {type(report).__name__}"
                )

        if not report_list:
            physical = tuple(model._physical_species())
            recorder._init_storage(names=physical, ledger_species=physical, names_locked=False, model=model)
            return recorder

        ledger_species = tuple(report_list[0].inventory_start.keys())
        expected_keys = set(ledger_species)
        for report in report_list[1:]:
            if set(report.inventory_start.keys()) != expected_keys:
                raise ValueError("All reports must cover the same species")

        recorder._init_storage(
            names=ledger_species,
            ledger_species=ledger_species,
            names_locked=True,
            model=model,
        )
        for report in report_list:
            recorder._check_gap(report.step_index)
            if report.step_index <= recorder._frontier:
                recorder.truncate(report.step_index - 1)
            res_sources = recorder._derived_reservoir_sources(report)
            recorder._append_ledger_entry(report, res_sources)
            recorder._frontier = int(report.step_index)
        return recorder

    @property
    def model(self):
        """Attached streaming model, or None after unpickling."""
        return self._model

    @property
    def species(self):
        """Tuple of recorded concentration names in stored export order."""
        return self._names

    @property
    def units(self):
        """Read-only mapping of declared model units captured at construction."""
        return MappingProxyType(self._units)

    @property
    def ledger_species(self):
        """Tuple of physical ledger species in stored order, empty before first append."""
        return self._ledger_species if self._names_locked else ()

    @property
    def rate_names(self):
        """Tuple of recorded rate names in first-seen order."""
        return tuple(self._rate_names)

    @property
    def time(self):
        """Copy of snapshot times as a 1D float64 array."""
        return np.array(self._snap_times, dtype=np.float64)

    @property
    def step_index(self):
        """Copy of snapshot step indices as a 1D int64 array."""
        return np.array(self._snap_steps, dtype=np.int64)

    @property
    def x(self):
        """Copy of Column depth coordinates, or None for Batch."""
        return None if self._x is None else self._x.copy()

    @property
    def every(self):
        """Snapshot stride on ``step_index``."""
        return self._every

    @property
    def keep_reports(self):
        """Whether ``StepReport`` objects are retained."""
        return self._keep_reports

    @property
    def reports(self):
        """Tuple of retained ``StepReport`` objects in step order."""
        if not self._keep_reports:
            raise RuntimeError("Recorder(keep_reports=True) is needed to keep StepReport objects")
        return tuple(self._reports)

    def _require_snapshots(self):
        if not self._snap_steps:
            raise ValueError(
                "Recorder has no profile snapshots; Recorder.from_reports() records ledgers only"
            )

    def _check_gap(self, step_index):
        if step_index > self._frontier + 1:
            raise ValueError(
                f"Recorder missed steps {self._frontier + 1} to {step_index - 1}; "
                "append every committed StepReport"
            )

    def _resolve_initial_live_names(self, conc_order, report):
        if self._selection is None:
            names = tuple(conc_order)
        else:
            if not self._selection.issubset(conc_order):
                raise ValueError("Model structure changed since the Recorder started; create a new Recorder")
            names = tuple(name for name in conc_order if name in self._selection)
        ledger_species = tuple(name for name in names if name in report.inventory_start)
        return names, ledger_species

    def _resolve_live_names(self, report):
        conc_order = _concentration_order(self._model)
        if not self._names_locked:
            return self._resolve_initial_live_names(conc_order, report)
        conc_set = set(conc_order)
        missing_snap = not conc_set.issuperset(self._names)
        missing_ledger = not set(report.inventory_start).issuperset(self._ledger_species)
        if missing_snap or missing_ledger:
            raise ValueError("Model structure changed since the Recorder started; create a new Recorder")
        return self._names, self._ledger_species

    def _read_live_reservoir_sources(self, report, ledger_species):
        sources = {}
        res_top = report.reservoir_top
        for name in ledger_species:
            if res_top is not None and name in res_top:
                res = self._model.species[name].get('_reservoir')
                sources[name] = float(res.source) * float(report.dt) if res is not None else np.nan
            else:
                sources[name] = np.nan
        return sources

    def _derived_reservoir_sources(self, report):
        sources = {}
        res_delta = report.reservoir_delta
        for name in self._ledger_species:
            if res_delta is not None and name in res_delta:
                sources[name] = (float(res_delta[name])
                                 - float(report.top_flux[name])
                                 - float(report.nonlocal_[name]))
            else:
                sources[name] = np.nan
        return sources

    def _lock_names(self, names, ledger_species):
        diagnostics = vars(self._model).get('diagnostics', {})
        n_existing_snaps = len(self._snap_steps)
        for name in names:
            if name not in self._snap_data:
                self._snap_data[name] = [np.full(self._N, np.nan, dtype=np.float64)
                                         for _ in range(n_existing_snaps)]
            self._kinds[name] = 'diagnostic' if name in diagnostics else 'species'
            self._name_units[name] = _concentration_unit(self._units, name)
        for term in _SPECIES_TERMS:
            for name in ledger_species:
                self._species_data[term].setdefault(name, [])
        self._names = names
        self._ledger_species = ledger_species
        self._names_locked = True

    def _append_ledger_entry(self, report, res_sources):
        prev_len = len(self._step_data['step_index'])
        self._step_data['t0'].append(float(report.t0))
        self._step_data['t1'].append(float(report.t1))
        self._step_data['dt'].append(float(report.dt))
        self._step_data['step_index'].append(int(report.step_index))
        self._step_data['clamp_count'].append(float(report.clamp_count))

        for name in self._ledger_species:
            self._append_species_ledger_entry(report, name, res_sources[name])

        self._append_rate_ledger_entry(report.rate_amounts, prev_len)
        self._append_stats_ledger_entry(report)

    def _append_species_ledger_entry(self, report, name, res_source):
        for term in _SPECIES_ARRAY_TERMS:
            val = getattr(report, term)[name]
            self._species_data[term][name].append(_copy_amount(val, self._is_batch))
        for term in ('top_flux', 'top_advective', 'bottom_flux', 'bottom_advective', 'nonlocal_'):
            self._species_data[term][name].append(float(getattr(report, term)[name]))
        self._species_data['clamp_counts'][name].append(
            float(report.clamp_counts.by_species.get(name, 0))
        )
        has_res = report.reservoir_top is not None and name in report.reservoir_top
        self._species_data['reservoir_top'][name].append(
            float(report.reservoir_top[name]) if has_res else np.nan
        )
        self._species_data['reservoir_delta'][name].append(
            float(report.reservoir_delta[name]) if has_res else np.nan
        )
        self._species_data['reservoir_source'][name].append(float(res_source))

    def _append_rate_ledger_entry(self, rate_amounts, prev_len):
        for rname in rate_amounts:
            if rname not in self._rate_data:
                self._rate_names.append(rname)
                self._rate_first_idx[rname] = prev_len
                self._rate_data[rname] = [np.nan] * prev_len
        for rname in self._rate_names:
            val = float(rate_amounts[rname]) if rname in rate_amounts else np.nan
            self._rate_data[rname].append(val)

    def _append_stats_ledger_entry(self, report):
        cc = report.clamp_counts
        for field_name in _CLAMP_SUMMARY_FIELDS:
            self._clamp_summary[field_name].append(float(getattr(cc, field_name)))

        self._has_reaction_stats.append(report.reaction_solver_stats is not None)
        rxn_vals = _extract_stats_row(report.reaction_solver_stats, _REACTION_STATS_FIELDS)
        for (field_name, _), val in zip(_REACTION_STATS_FIELDS, rxn_vals):
            self._reaction_stats[field_name].append(val)

        self._has_monolithic_stats.append(report.monolithic_solver_stats is not None)
        mono_vals = _extract_stats_row(report.monolithic_solver_stats, _MONOLITHIC_STATS_FIELDS)
        for (field_name, _), val in zip(_MONOLITHIC_STATS_FIELDS, mono_vals):
            self._monolithic_stats[field_name].append(val)

    def _validate_append(self, report):
        if self._model is None:
            raise RuntimeError(
                "This Recorder has no model (it was unpickled). Call attach(model) to continue recording"
            )
        if not isinstance(report, StepReport):
            raise TypeError(
                f"append() expects the StepReport returned by step(), got {type(report).__name__}"
            )
        if report.step_index != self._model.step_index or report.t1 != self._model.current_time:
            raise ValueError(
                f"append() needs the report of the step just committed "
                f"(step_index {self._model.step_index}), got step_index {report.step_index}. "
                "Use Recorder.from_reports() for stored reports"
            )
        self._check_gap(report.step_index)

    def _read_live_snapshot(self, names):
        snapshot = {name: _read_profile(self._model, name) for name in names}
        if any(val is None for val in snapshot.values()):
            raise ValueError("Model structure changed since the Recorder started; create a new Recorder")
        return snapshot

    def _should_take_snapshot(self, step_index):
        if step_index % self._every == 0:
            return True
        return not self._from_reports and (not self._snap_steps or self._snap_steps[0] >= step_index)

    def append(self, report: StepReport) -> StepReport:
        """Record one committed ``StepReport`` and return it unchanged.

        Automatically rolls back recorded entries beyond ``report.step_index - 1``
        when ``report.step_index <= frontier`` (covering checkpoint retries and
        ``reset()``). Raises without mutating the Recorder on detached, wrong-type,
        stale, gap, or structure-change errors.

        Args:
            report (StepReport): Report returned by the immediately preceding
                ``model.step(dt)`` call.

        Returns:
            StepReport: The same ``report`` object passed in.
        """
        self._validate_append(report)
        names, ledger_species = self._resolve_live_names(report)
        take_snapshot = self._should_take_snapshot(report.step_index)
        snapshot = self._read_live_snapshot(names) if take_snapshot else None
        res_sources = self._read_live_reservoir_sources(report, ledger_species)

        if report.step_index <= self._frontier:
            self.truncate(report.step_index - 1)
        if not self._names_locked:
            self._lock_names(names, ledger_species)

        self._append_ledger_entry(report, res_sources)
        if snapshot is not None:
            self._append_snapshot(report.t1, report.step_index, snapshot)
        if self._keep_reports:
            self._reports.append(report)
        self._frontier = int(report.step_index)
        return report

    def _append_snapshot(self, t1, step_index, snapshot):
        self._snap_times.append(float(t1))
        self._snap_steps.append(int(step_index))
        for name in self._names:
            self._snap_data[name].append(snapshot[name])

    def truncate(self, step_index):
        """Drop all recorded entries with ``step_index`` greater than the given value.

        Args:
            step_index (int): Non-negative step index to keep through.
        """
        if (not isinstance(step_index, (int, np.integer))
                or isinstance(step_index, (bool, np.bool_, np.timedelta64))):
            raise TypeError(f"step_index must be an integer, got {step_index!r}")
        step_index = int(step_index)
        if step_index < 0:
            raise ValueError(f"step_index must be >= 0, got {step_index!r}")

        self._truncate_snapshots(step_index)
        self._truncate_ledger(step_index)
        if self._keep_reports:
            self._reports = [r for r in self._reports if r.step_index <= step_index]
        self._frontier = min(self._frontier, step_index)

    def _truncate_snapshots(self, step_index):
        keep = sum(1 for idx in self._snap_steps if idx <= step_index)
        if keep < len(self._snap_steps):
            del self._snap_times[keep:]
            del self._snap_steps[keep:]
            for cols in self._snap_data.values():
                del cols[keep:]

    def _truncate_rates(self, keep):
        kept_rates = [r for r in self._rate_names if self._rate_first_idx[r] < keep]
        for r in list(self._rate_data):
            if r not in kept_rates:
                del self._rate_data[r]
                del self._rate_first_idx[r]
            else:
                del self._rate_data[r][keep:]
        self._rate_names = kept_rates

    def _truncate_stats(self, keep):
        for mapping in (self._clamp_summary, self._reaction_stats, self._monolithic_stats):
            for values in mapping.values():
                del values[keep:]
        del self._has_reaction_stats[keep:]
        del self._has_monolithic_stats[keep:]

    def _truncate_ledger(self, step_index):
        steps = self._step_data['step_index']
        keep = sum(1 for idx in steps if idx <= step_index)
        if keep == len(steps):
            return
        for values in self._step_data.values():
            del values[keep:]
        for term_map in self._species_data.values():
            for values in term_map.values():
                del values[keep:]
        self._truncate_rates(keep)
        self._truncate_stats(keep)

    def concentration(self, name):
        """Return recorded concentration snapshots for ``name`` as shape ``(N, n_snapshots)``.

        Args:
            name (str): Recorded species or diagnostic name.

        Returns:
            numpy.ndarray: Float64 copy of recorded profiles.
        """
        self._require_snapshots()
        if name not in self._snap_data:
            raise ValueError(f"Unknown species {name!r}. Recorded: {', '.join(self._names) or 'none'}")
        return np.stack(self._snap_data[name], axis=1).astype(np.float64, copy=True)

    def _species_ledger(self, term, name):
        if name not in self._species_data[term]:
            raise ValueError(
                f"Unknown species {name!r}. Recorded: {', '.join(self._ledger_species) or 'none'}"
            )
        values = self._species_data[term][name]
        if self._is_batch and term in _SPECIES_ARRAY_TERMS:
            if not values:
                return np.empty((0, self._N), dtype=np.float64)
            return np.stack(values, axis=0).astype(np.float64, copy=True)
        return np.array(values, dtype=np.float64)

    def ledger(self, term, name=None) -> np.ndarray:
        """Return a numpy copy of an every-step ledger term.

        Args:
            term (str): Ledger term name (step, species, or ``'rate_amounts'``).
            name (str | None): Ledger species name or rate name when required;
                must be None for step-level terms.

        Returns:
            numpy.ndarray: Float64 copy (int64 for ``'step_index'``) with one
            leading axis per recorded step.
        """
        if not isinstance(term, str) or term not in _ALL_LEDGER_TERMS:
            raise ValueError(f"Unknown ledger term {term!r}. Terms: {', '.join(_ALL_LEDGER_TERMS)}")
        if term in _STEP_TERMS:
            if name is not None:
                raise ValueError(f"Ledger term {term!r} takes no name")
            dtype = np.int64 if term == 'step_index' else np.float64
            return np.array(self._step_data[term], dtype=dtype)
        if name is None:
            raise ValueError(f"Ledger term {term!r} needs a name")
        if term in _RATE_TERMS:
            if name not in self._rate_data:
                raise ValueError(f"Unknown rate {name!r}. Recorded: {', '.join(self._rate_names) or 'none'}")
            return np.array(self._rate_data[name], dtype=np.float64)
        return self._species_ledger(term, name)

    def _validate_budget_requested(self, species):
        if species is None:
            return None
        requested = _requested_names(species)
        for name in requested:
            if name not in self._ledger_species:
                raise ValueError(
                    f"Unknown species {name!r}. Recorded: {', '.join(self._ledger_species) or 'none'}"
                )
        return requested

    def _reservoir_species(self):
        return [
            name for name in self._ledger_species
            if any(not np.isnan(val) for val in self._species_data['reservoir_delta'][name])
        ]

    def _select_budget_species(self, species, scope):
        requested = self._validate_budget_requested(species)
        if scope == 'sediment':
            return list(self._ledger_species) if requested is None else requested

        res_species = self._reservoir_species()
        if not res_species:
            raise ValueError(
                f"scope={scope!r} requires a Column with a Reservoir top boundary; "
                "no recorded step has reservoir data"
            )
        if requested is None:
            return res_species
        res_set = set(res_species)
        for name in requested:
            if name not in res_set:
                raise ValueError(
                    f"Species {name!r} has no Reservoir in any recorded step; scope={scope!r} needs one"
                )
        return requested

    def _sediment_step_terms(self, k, name):
        sp = self._species_data
        inv_change = sp['inventory_end'][name][k] - sp['inventory_start'][name][k]
        top = sp['top_flux'][name][k]
        bot = sp['bottom_flux'][name][k]
        nl = sp['nonlocal_'][name][k]
        rxn = sp['reaction_amounts'][name][k]
        clp = sp['clamp_amounts'][name][k]
        hnr = sp['henry_amounts'][name][k]
        ab = sp['acid_base_amounts'][name][k]
        residual = inv_change + (top + bot) + nl - (0 + rxn + clp + hnr + ab)
        return (inv_change, top, bot, nl, rxn, clp, hnr, ab, residual)

    def _reservoir_step_terms(self, k, name):
        sp = self._species_data
        rdelta = sp['reservoir_delta'][name][k]
        top = sp['top_flux'][name][k]
        nl = sp['nonlocal_'][name][k]
        src = sp['reservoir_source'][name][k]
        residual = rdelta - (top + nl + src)
        return (rdelta, top, nl, src, residual)

    def _combined_step_terms(self, k, name):
        sp = self._species_data
        inv_change = sp['inventory_end'][name][k] - sp['inventory_start'][name][k]
        rdelta = sp['reservoir_delta'][name][k]
        src = sp['reservoir_source'][name][k]
        bot = sp['bottom_flux'][name][k]
        rxn = sp['reaction_amounts'][name][k]
        clp = sp['clamp_amounts'][name][k]
        hnr = sp['henry_amounts'][name][k]
        ab = sp['acid_base_amounts'][name][k]
        residual = inv_change + rdelta + bot - (src + rxn + clp + hnr + ab)
        return (inv_change, rdelta, src, bot, rxn, clp, hnr, ab, residual)

    def _append_budget_entry(self, cols, s_idx, t0, t1, name, term_names, values, cell_range):
        step_indices, t0s, t1s, cells, sp_col, term_col, amounts = cols
        if cell_range is None:
            for tname, val in zip(term_names, values):
                step_indices.append(s_idx)
                t0s.append(t0)
                t1s.append(t1)
                sp_col.append(name)
                term_col.append(tname)
                amounts.append(_scalar_value(val))
            return
        n_cells = len(cell_range)
        for tname, val in zip(term_names, values):
            vec = val.tolist() if isinstance(val, np.ndarray) else [float(val)] * n_cells
            step_indices.extend([s_idx] * n_cells)
            t0s.extend([t0] * n_cells)
            t1s.extend([t1] * n_cells)
            cells.extend(cell_range)
            sp_col.extend([name] * n_cells)
            term_col.extend([tname] * n_cells)
            amounts.extend(vec)

    def _build_budget_rows(self, selected, scope, has_cell):
        term_names = {
            'sediment': _SEDIMENT_TERMS,
            'reservoir': _RESERVOIR_TERMS,
            'combined': _COMBINED_TERMS,
        }[scope]
        term_fn = {
            'sediment': self._sediment_step_terms,
            'reservoir': self._reservoir_step_terms,
            'combined': self._combined_step_terms,
        }[scope]

        cols = ([], [], [], [], [], [], [])
        n_steps = len(self._step_data['step_index'])
        cell_range = list(range(self._N)) if has_cell else None

        for k in range(n_steps):
            s_idx = self._step_data['step_index'][k]
            t0 = self._step_data['t0'][k]
            t1 = self._step_data['t1'][k]
            for name in selected:
                if scope != 'sediment' and np.isnan(self._species_data['reservoir_delta'][name][k]):
                    continue
                self._append_budget_entry(cols, s_idx, t0, t1, name, term_names, term_fn(k, name), cell_range)
        return cols

    def budget(self, species=None, *, scope='sediment'):
        """Return a per-step mass-balance DataFrame (requires pandas).

        Boundary and ``nonlocal_`` terms are outward-positive from the
        sediment. ``reaction``, ``clamp``, ``henry``, and ``acid_base`` are
        positive when adding to the species. ``reservoir_delta`` is positive
        when the reservoir gains, and ``source`` is ``S * dt`` positive into
        the reservoir.

        Note that one-shot ``Reservoir(conc=...)`` resets change the reservoir
        outside any step; ``reservoir_delta`` is measured from the reset value,
        so summing ``reservoir_delta`` over steps does not equal
        ``H * (C_top_end - C_top_start)`` when resets occurred.

        Args:
            species (str | Iterable[str] | None): Optional species subset.
            scope (str): ``'sediment'`` (default), ``'reservoir'``, or
                ``'combined'``.

        Returns:
            pandas.DataFrame: Long-format per-step balance table.
        """
        from porousmedialab import export
        pd = export._require('pandas', 'budget')
        if not isinstance(scope, str) or scope not in _BUDGET_SCOPES:
            raise ValueError("scope must be 'sediment', 'reservoir' or 'combined'")
        selected = self._select_budget_species(species, scope)
        has_cell = self._is_batch and self._N > 1
        step_indices, t0s, t1s, cells, sp_col, term_col, amounts = self._build_budget_rows(
            selected, scope, has_cell
        )
        n_rows = len(step_indices)
        columns = {
            'step_index': pd.Series(step_indices, dtype=np.int64),
            't0': pd.Series(t0s, dtype=np.float64),
            't1': pd.Series(t1s, dtype=np.float64),
        }
        if has_cell:
            columns['cell'] = pd.Series(cells, dtype=np.int64)
        columns['species'] = pd.Series(sp_col, dtype=object)
        columns['term'] = pd.Series(term_col, dtype=object)
        columns['amount'] = pd.Series(amounts, dtype=np.float64)
        columns['unit'] = pd.Series([self._balance_unit] * n_rows, dtype=object)
        return pd.DataFrame(columns)

    def solver_stats(self):
        """Return per-step clamp and solver telemetry as a pandas.DataFrame.

        Rows hold per-step telemetry. Compared against the model's cumulative
        stats since the last ``reset()`` or ``set_state()``:

        - counter fields sum across rows to the model value;
        - ``max_*`` and ``max_step_taken`` match the column maximum;
        - ``min_step`` matches the column minimum;
        - ``last_*`` and ``backend`` match the final row.

        Returns:
            pandas.DataFrame: One row per recorded step.
        """
        from porousmedialab import export
        pd = export._require('pandas', 'solver_stats')
        columns = {
            'step_index': pd.Series(self._step_data['step_index'], dtype=np.int64),
            't0': pd.Series(self._step_data['t0'], dtype=np.float64),
            't1': pd.Series(self._step_data['t1'], dtype=np.float64),
            'dt': pd.Series(self._step_data['dt'], dtype=np.float64),
            'clamp_count': pd.Series(self._step_data['clamp_count'], dtype=np.float64),
        }
        for field_name in _CLAMP_SUMMARY_FIELDS:
            columns[f'clamp_{field_name}'] = pd.Series(self._clamp_summary[field_name], dtype=np.float64)
        if any(self._has_reaction_stats):
            for field_name, is_num in _REACTION_STATS_FIELDS:
                dtype = np.float64 if is_num else object
                columns[f'reaction_{field_name}'] = pd.Series(self._reaction_stats[field_name], dtype=dtype)
        if any(self._has_monolithic_stats):
            for field_name, is_num in _MONOLITHIC_STATS_FIELDS:
                dtype = np.float64 if is_num else object
                columns[f'monolithic_{field_name}'] = pd.Series(self._monolithic_stats[field_name], dtype=dtype)
        return pd.DataFrame(columns)

    def _dataset_attrs_for_export(self, export, cf_metadata):
        if self._model is not None:
            return export._dataset_attrs(self._model, cf_metadata=cf_metadata)
        attrs = dict(self._frozen_dataset_attrs or {})
        if cf_metadata:
            if 'pml_version' in attrs:
                raise ValueError(
                    "Constant 'pml_version' has the name of a metadata attribute. "
                    "Rename the constant to export the model with cf_metadata=True."
                )
            import porousmedialab
            attrs['pml_version'] = porousmedialab.__version__
        return attrs

    def to_xarray(self, *, cf_metadata=False, include_grid=False):
        """Return recorded snapshots as an xarray.Dataset (requires xarray).

        Rates are not included because the Recorder does not store rate
        profiles. Dataset attributes come from the attached model when live,
        or from the values frozen at pickling when detached.

        Args:
            cf_metadata (bool): If True, append CF-style coordinate attributes
                and ``pml_version`` (no ``Conventions`` attribute is written).
            include_grid (bool): If True on a Column, include ``porosity``
                (when defined) and ``control_volumes`` on ``x``.

        Returns:
            xarray.Dataset: Copy of recorded concentration snapshots.
        """
        from porousmedialab import export
        xr = export._require('xarray', 'to_xarray')
        cf_metadata = _require_bool(cf_metadata, 'cf_metadata')
        include_grid = _require_bool(include_grid, 'include_grid')
        self._require_snapshots()
        if include_grid and self._axis != 'x':
            raise ValueError("include_grid=True requires a Column; Batch has no spatial grid")

        coord_attrs = (export._apply_cf_coordinate_attrs(self._coordinate_attrs, self._axis)
                       if cf_metadata
                       else {k: dict(v) for k, v in self._coordinate_attrs.items()})
        grid_coords = (export._grid_coords(self._porosity, self._control_volumes, self._N,
                                           self._units.get('length'))
                       if include_grid else None)
        variables = [
            (name, self._kinds[name], self.concentration(name),
             export._units_attr(self._name_units[name]))
            for name in self._names
        ]
        dataset_attrs = self._dataset_attrs_for_export(export, cf_metadata)
        return export._build_dataset(
            xr, self.time, self._axis, self._axis_values,
            variables, coord_attrs, dataset_attrs, grid_coords,
        )

    def to_dataframe(self, species=None, *, x=None, time=None, include='species', units=False):
        """Return recorded snapshots as a long pandas.DataFrame (requires pandas).

        Args:
            species (str | Iterable[str] | None): Optional subset of names.
            x (float | Sequence[float] | None): Nearest depth selector (Column).
            time (float | Sequence[float] | None): Nearest snapshot time selector.
            include (str): ``'species'`` (default) or ``'all'`` (adds ``kind``).
                ``'rates'`` raises ``ValueError`` because rate profiles are not
                recorded.
            units (bool): If True, append a trailing ``unit`` column.

        Returns:
            pandas.DataFrame: Long-format table over the snapshot grid.
        """
        from porousmedialab import export
        pd = export._require('pandas', 'to_dataframe')
        if include == 'rates':
            raise ValueError(
                "Recorder records no rate profiles; use ledger('rate_amounts', name) or budget()"
            )
        if not isinstance(include, str) or include not in ('species', 'all'):
            raise ValueError(f"include must be 'species', 'rates' or 'all', got {include!r}")
        units = _require_bool(units, 'units')
        self._require_snapshots()
        items = _select_recorder_dataframe_items(self, species, include)
        return export._build_dataframe(
            pd, self.time, self._axis, self._axis_values, self._N, self._model_class, items,
            x=x, time=time, include_kind=include != 'species', include_units=units,
        )

    def to_netcdf(self, path, **kwargs):
        """Write recorded snapshots to a NetCDF file (requires xarray and h5netcdf).

        Uses ``self.to_xarray(cf_metadata=True)`` and defaults ``engine`` to
        ``'h5netcdf'``.

        Args:
            path (str | os.PathLike): Destination NetCDF path.
            **kwargs: Extra keyword arguments forwarded to
                ``xarray.Dataset.to_netcdf()``.

        Returns:
            None: Matches ``xarray.Dataset.to_netcdf()`` for path targets.
        """
        from porousmedialab import export
        export._require('xarray', 'to_netcdf')
        kwargs.setdefault('engine', 'h5netcdf')
        if kwargs['engine'] == 'h5netcdf':
            export._require('h5netcdf', 'to_netcdf')
        ds = self.to_xarray(cf_metadata=True)
        return ds.to_netcdf(path, **kwargs)

    def attach(self, model):
        """Attach this Recorder to a compatible streaming model to resume recording.

        Verifies model class name, ``N``, bitwise ``x`` (Column), and that every
        recorded name is recordable on ``model``. Does not take a snapshot and
        preserves the current frontier; the next ``append()`` applies normal
        gap and rollback rules.

        Args:
            model (Batch | Column): Compatible streaming model.
        """
        _validate_streaming_model(model)
        if type(model).__name__ != self._model_class:
            raise ValueError(
                f"Model class mismatch: Recorder expects {self._model_class}, got {type(model).__name__}"
            )
        if model.N != self._N:
            raise ValueError(f"Model N mismatch: Recorder has N={self._N}, got N={model.N}")
        if self._x is not None:
            model_x = np.asarray(model.x, dtype=np.float64)
            if model_x.shape != self._x.shape or model_x.tobytes() != self._x.tobytes():
                raise ValueError("Model depth grid x mismatch: grid must match bitwise")
        recordable = set(_recordable_order(model))
        missing = [name for name in self._names if name not in recordable]
        if missing:
            raise ValueError(f"Model species mismatch: missing recorded species {', '.join(missing)}")
        self._model = model

    def __getstate__(self):
        if self._keep_reports and self._reports:
            raise TypeError(
                "Recorder(keep_reports=True) holds StepReport objects, which cannot be pickled. "
                "Use keep_reports=False to pickle a Recorder"
            )
        if self._model is not None:
            from porousmedialab import export
            frozen_attrs = export._dataset_attrs(self._model)
        else:
            frozen_attrs = dict(self._frozen_dataset_attrs or {})
        state = {k: v for k, v in self.__dict__.items() if k != '_model'}
        state['_frozen_dataset_attrs'] = frozen_attrs
        return state

    def __setstate__(self, state):
        self.__dict__.update(state)
        self._model = None
        rows = len(self._step_data['t1'])
        for columns, fields in (
            (self._clamp_summary, ((name, True) for name in _CLAMP_SUMMARY_FIELDS)),
            (self._reaction_stats, _REACTION_STATS_FIELDS),
            (self._monolithic_stats, _MONOLITHIC_STATS_FIELDS),
        ):
            for name, numeric in fields:
                values = columns.setdefault(name, [])
                values.extend([np.nan if numeric else None] * (rows - len(values)))
