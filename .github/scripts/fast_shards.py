"""Run one of twelve fast test shards or verify coverage across them."""

import argparse
from collections import Counter
import json
from pathlib import Path


# Split the heaviest files by test function. Unassigned tests, including the
# first group of monolithic cycles, go to the last shard.
HEAVY_FILES = (
    {
        ("tests/test_reaction_backend.py", 1, 2),
        ("tests/test_ros3_crossing.py", 1, 2),
        "tests/test_argument_floor.py",
        "tests/test_streaming_step.py",
    },
    {
        ("tests/test_monolithic_depletion.py", 2, 3),
    },
    {
        ("tests/test_monolithic_cycles.py", 1, 2),
        "tests/test_clip_depletion.py",
        "tests/test_negative_policy.py",
        "tests/test_ros3_lost_supply.py",
        "tests/test_zero_reads.py",
    },
    {
        ("tests/test_monolithic_depletion.py", 3, 6),
        "tests/test_batched_stiff.py",
        "tests/test_clip_call_repeat.py",
        "tests/test_monolithic_solver.py",
    },
    {
        ("tests/test_reaction_backend.py", 0, 2),
        ("tests/test_ros3_crossing.py", 0, 2),
        "tests/test_unused_branch.py",
    },
    {
        ("tests/test_monolithic_near_zero.py", 0, 3),
        "tests/test_clamp_spellings.py",
        "tests/test_species_atol.py",
    },
    {
        ("tests/test_monolithic_depletion.py", 1, 3),
    },
    {
        "tests/test_monolithic_api.py",
        "tests/test_monolithic_crossing.py",
    },
    {
        ("tests/test_monolithic_depletion.py", 0, 6),
        "tests/test_curved_clamp.py",
        "tests/test_relu_kink.py",
    },
    {
        ("tests/test_monolithic_near_zero.py", 1, 3),
        "tests/test_monolithic_ledger.py",
        "tests/test_monolithic_reservoir.py",
        "tests/test_ros3_sparse.py",
    },
    {
        ("tests/test_monolithic_near_zero.py", 2, 3),
        "tests/test_implicit_ph.py",
    },
)
SHARDS = range(1, len(HEAVY_FILES) + 2)


class FastShard:
    def __init__(self, shard):
        self.shard = shard
        self.collected = []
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
            matching_shards = [
                index for index, entries in enumerate(HEAVY_FILES, start=1)
                if path in entries or any(
                    isinstance(entry, tuple) and entry[0] == path and group_idx % entry[2] == entry[1]
                    for entry in entries
                )
            ]
            if self.shard in (matching_shards or [SHARDS[-1]]):
                selected.append(item)
            else:
                deselected.append(item)
        items[:] = selected
        config.hook.pytest_deselected(items=deselected)

    def pytest_runtest_logfinish(self, nodeid):
        self.completed.append(nodeid)


def run_shard(shard, reports):
    import pytest

    plugin = FastShard(shard)
    result = pytest.main(["tests/"], plugins=[plugin])
    if result == pytest.ExitCode.OK:
        reports.mkdir(parents=True, exist_ok=True)
        report = {"collected": plugin.collected, "completed": plugin.completed}
        (reports / f"shard-{shard}.json").write_text(json.dumps(report), encoding="utf-8")
    return result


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
    args = parser.parse_args()
    if args.shard is None:
        verify_coverage(args.reports)
        return 0
    return run_shard(args.shard, args.reports)


if __name__ == "__main__":
    raise SystemExit(main())
