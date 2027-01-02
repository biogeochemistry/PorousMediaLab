"""Run one of fourteen fast test shards or verify coverage across them."""

import argparse
from collections import Counter
import json
from itertools import chain
from pathlib import Path
import resource
import subprocess
import sys
from tempfile import TemporaryDirectory
from time import perf_counter


# Split the heaviest files by test function. Unassigned tests, including the
# first group of monolithic cycles, go to the last shard.
HEAVY_FILES = (
    {
        "tests/test_argument_floor.py",
        "tests/test_repeat_stats.py",
        "tests/test_ros3_end_of_step.py",
        "tests/test_switch_compiled.py",
    },
    {
        ("tests/test_monolithic_depletion.py", 2, 3),
        "tests/test_nonuniform_column.py",
    },
    {
        ("tests/test_reaction_backend.py", 0, 2),
        "tests/test_clamp_spellings.py",
        "tests/test_clip_depletion.py",
        "tests/test_negative_policy.py",
    },
    {
        ("tests/test_reaction_backend.py", 1, 2),
        ("tests/test_ros3_crossing.py", 1, 4),
        "tests/test_switch_passes.py",
    },
    {
        ("tests/test_ros3_crossing.py", 0, 2),
        "tests/test_monolithic_api.py",
        "tests/test_streaming_step.py",
    },
    {
        ("tests/test_monolithic_near_zero.py", 0, 3),
        "tests/test_positivity_rejection.py",
        "tests/test_ros3_lost_supply.py",
        "tests/test_species_atol.py",
    },
    {
        ("tests/test_monolithic_depletion.py", 1, 3),
        "tests/test_switch_ramp.py",
    },
    {
        ("tests/test_monolithic_cycles.py", 1, 2),
        "tests/test_monolithic_crossing.py",
        ("tests/test_monolithic_near_zero.py", 2, 6),
        ("tests/test_monolithic_near_zero.py", 10, 12),
    },
    {
        "tests/test_curved_clamp.py",
        "tests/test_monolithic_reservoir.py",
        "tests/test_unused_branch.py",
        "tests/test_zero_reads.py",
    },
    {
        ("tests/test_monolithic_depletion.py", 3, 6),
        ("tests/test_ros3_crossing.py", 3, 4),
        "tests/test_monolithic_ledger.py",
    },
    {
        "tests/test_clip_call_repeat.py",
        "tests/test_relu_kink.py",
        "tests/test_ros3_sparse.py",
    },
    {
        ("tests/test_monolithic_depletion.py", 0, 6),
        "tests/test_batched_stiff.py",
        "tests/test_monolithic_solver.py",
    },
    {
        "tests/test_implicit_ph.py",
        ("tests/test_monolithic_near_zero.py", 1, 6),
        ("tests/test_monolithic_near_zero.py", 4, 12),
        ("tests/test_monolithic_near_zero.py", 5, 6),
    },
)
SHARDS = range(1, len(HEAVY_FILES) + 2)
PARTS = range(1, 5)


def shard_owners(path, group_idx):
    matches = [
        shard for shard, entries in enumerate(HEAVY_FILES, start=1)
        if path in entries or any(
            isinstance(entry, tuple) and entry[0] == path and group_idx % entry[2] == entry[1]
            for entry in entries
        )
    ]
    return matches or [SHARDS[-1]]


def part_bounds(size, part):
    count, extra = divmod(size, len(PARTS))
    previous = part - 1
    start = previous * count + min(previous, extra)
    end = part * count + min(part, extra)
    return start, end


class FastShard:
    def __init__(self, shard, part=None):
        self.shard = shard
        self.part = part
        self.collected = []
        self.selected = []
        self.completed = []

    def pytest_itemcollected(self, item):
        self.collected.append(item.nodeid)

    def pytest_collection_modifyitems(self, config, items):
        split_groups = {}
        selected, deselected = [], []
        for item in items:
            path = item.path.relative_to(config.rootpath).as_posix()
            base = item.nodeid.split("[", 1)[0]
            groups = split_groups.setdefault(path, {})
            group_idx = groups.setdefault(base, len(groups))
            if self.shard in shard_owners(path, group_idx):
                selected.append(item)
            else:
                deselected.append(item)
        if self.part is not None:
            start, end = part_bounds(len(selected), self.part)
            deselected.extend(selected[:start])
            deselected.extend(selected[end:])
            selected = selected[start:end]
        items[:] = selected
        self.selected = [item.nodeid for item in selected]
        config.hook.pytest_deselected(items=deselected)

    def pytest_runtest_logfinish(self, nodeid):
        self.completed.append(nodeid)


def write_report(path, report):
    path.write_text(json.dumps(report), encoding="utf-8")


def run_part(shard, part, reports, collect_only):
    import pytest

    started = perf_counter()
    plugin = FastShard(shard, part)
    args = ["tests/", "--collect-only"] if collect_only else ["tests/"]
    result = pytest.main(args, plugins=[plugin])
    elapsed = (perf_counter() - started) / 60
    rss_unit = 1 if sys.platform == "darwin" else 1024
    peak_gb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss * rss_unit / 1e9
    print(f"Shard {shard}, part {part}/{len(PARTS)}: {len(plugin.selected)} tests, "
          f"{elapsed:.2f} min, peak {peak_gb:.2f} GB", flush=True)
    report = {"collected": plugin.collected, "selected": plugin.selected, "completed": plugin.completed}
    write_report(reports / f"part-{part}.json", report)
    if result == pytest.ExitCode.NO_TESTS_COLLECTED and plugin.collected and not plugin.selected:
        return 0
    return result


def combine_parts(shard, reports, collect_only):
    parts = [json.loads((reports / f"part-{part}.json").read_text(encoding="utf-8")) for part in PARTS]
    collected = parts[0]["collected"]
    if not collected or any(part["collected"] != collected for part in parts):
        raise SystemExit(f"Shard {shard} parts did not collect the same tests")
    key = "selected" if collect_only else "completed"
    selected = list(chain.from_iterable(part["selected"] for part in parts))
    combined = list(chain.from_iterable(part[key] for part in parts))
    if Counter(combined) != Counter(set(selected)):
        raise SystemExit(f"Shard {shard} parts did not account for each selected test once")
    return {"collected": collected, key: combined}


def run_shard(shard, reports, collect_only):
    reports.mkdir(parents=True, exist_ok=True)
    name = f"selection-{shard}.json" if collect_only else f"shard-{shard}.json"
    output = reports / name
    output.unlink(missing_ok=True)
    with TemporaryDirectory(dir=reports) as parts:
        commands = [sys.executable, "-P", str(Path(__file__).resolve()), parts, "--shard", str(shard)]
        if collect_only:
            commands.append("--collect-only")
        failures = []
        for part in PARTS:
            started = perf_counter()
            result = subprocess.run([*commands, "--part", str(part)], check=False)
            if not (Path(parts) / f"part-{part}.json").exists():
                elapsed = (perf_counter() - started) / 60
                print(f"\nShard {shard}, part {part}/{len(PARTS)}: tests unavailable, "
                      f"{elapsed:.2f} min, peak unavailable (exit {result.returncode})", flush=True)
                failures.append(result.returncode or 1)
            elif result.returncode:
                failures.append(result.returncode)
        if failures:
            print(f"Shard {shard} part exit codes: {failures}", flush=True)
            return 1
        write_report(output, combine_parts(shard, Path(parts), collect_only))
    return 0


def verify_coverage(reports):
    expected = None
    completed = Counter()
    for shard in SHARDS:
        report = json.loads((reports / f"shard-{shard}.json").read_text(encoding="utf-8"))
        collected = Counter(report["collected"])
        if not collected or any(count != 1 for count in collected.values()):
            raise SystemExit(f"Shard {shard} collected no tests or duplicate node IDs")
        if expected is not None and collected != expected:
            raise SystemExit(f"Shard {shard} collected a different set of node IDs")
        expected = collected
        shard_completed = report["completed"]
        if not shard_completed:
            raise SystemExit(f"Shard {shard} completed no tests")
        completed.update(shard_completed)
        print(f"Shard {shard}: {len(shard_completed)} completed tests")

    missing = expected.keys() - completed.keys()
    unexpected = completed.keys() - expected.keys()
    repeated = {nodeid for nodeid, count in completed.items() if count > 1}
    if missing or unexpected or repeated:
        raise SystemExit(
            f"Fast test coverage mismatch\n"
            f"Missing: {sorted(missing)}\n"
            f"Unexpected: {sorted(unexpected)}\n"
            f"Repeated: {sorted(repeated)}"
        )
    print(f"All {len(expected)} collected tests completed exactly once across {len(SHARDS)} shards")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", type=Path)
    parser.add_argument("--shard", type=int, choices=SHARDS, help="run a shard instead of verifying")
    parser.add_argument("--part", type=int, choices=PARTS, help=argparse.SUPPRESS)
    parser.add_argument("--collect-only", action="store_true", help="report selections without running tests")
    args = parser.parse_args()
    if args.shard is None:
        if args.part is not None or args.collect_only:
            parser.error("--part and --collect-only require --shard")
        verify_coverage(args.reports)
        return 0
    if args.part is not None:
        return run_part(args.shard, args.part, args.reports, args.collect_only)
    return run_shard(args.shard, args.reports, args.collect_only)


if __name__ == "__main__":
    raise SystemExit(main())
